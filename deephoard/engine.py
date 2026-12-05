"""Surname-token LLR engine for the fine-tuned TrOCR-style recogniser ("e10"), encoder run once per line.

score of a candidate = sum of log p(surname tokens | line image, left context ending with the surname form).
The decoder is causal and only the surname tokens are summed, so the text is cut after the surname: same numbers,
shorter sequences.
"""
from __future__ import annotations

import logging
import subprocess
import sys
import time
from pathlib import Path

import torch
from PIL import Image

# transformers pulls in torch.distributed, which notes on macOS that it cannot redirect output
logging.getLogger("torch.distributed.elastic.multiprocessing.redirects").setLevel(logging.ERROR)
from transformers import TrOCRProcessor, VisionEncoderDecoderModel
from transformers.modeling_outputs import BaseModelOutput

from . import config
from .device import DEVICE, synchronize


class Proc(TrOCRProcessor):
    def __init__(self, image_processor, tokenizer):
        self.image_processor = image_processor
        self.tokenizer = tokenizer
        self.current_processor = self.image_processor
        self.chat_template = None


def gpu_free_mib() -> tuple[int, int]:
    out = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.free,memory.total", "--format=csv,noheader,nounits"], text=True)
    f, t = (int(x) for x in out.strip().splitlines()[0].split(","))
    return f, t


def guard(max_frac: float = 0.6, need_mib: int = 6000) -> float:
    """Refuse to start when the GPU has too little free memory; cap this process's share of it."""
    if DEVICE != "cuda":  # nvidia-smi and the memory fraction are CUDA-only; MPS/CPU share system memory
        print(f"device {DEVICE}: no GPU memory guard", flush=True)
        return 1.0
    free, total = gpu_free_mib()
    if free < need_mib + 1500:
        sys.exit(f"GPU free {free} MiB < {need_mib + 1500}: not starting")
    frac = min(max_frac, (free - 1500) / total)
    torch.cuda.set_per_process_memory_fraction(frac)
    print(f"gpu free {free}/{total} MiB, fraction {frac:.2f}", flush=True)
    return frac


def crop(page: Image.Image, bbox, tw: int, th: int) -> Image.Image:
    x0, y0, x1, y1 = bbox
    im = page.crop((max(0, x0 - 8), max(0, y0 - 8), x1 + 8, y1 + 8))
    if im.width / max(1, im.height) < tw / th:
        canvas = Image.new("L", (int(im.height * tw / th), im.height), im.resize((1, 1)).getpixel((0, 0)))
        canvas.paste(im, (0, 0))
        im = canvas
    return im.convert("RGB")


class Engine:
    def __init__(self, model_path: Path | None = None, max_frac: float = 0.6, enc_batch: int = 16, dec_batch: int = 192,
                 need_mib: int = 6000):
        model_path = Path(model_path or config.E10)
        if not model_path.exists():
            sys.exit(f"recogniser not found: {model_path}\nthe e10 weights are not public: request them at https://github.com/DenisGradov/DeepHoard/issues, then put the model folder there or set DEEPHOARD_E10")
        guard(max_frac, need_mib)
        try:
            self.proc = Proc.from_pretrained(str(model_path))
        except Exception:
            self.proc = TrOCRProcessor.from_pretrained(str(model_path))
        self.tok = self.proc.tokenizer
        self.model = VisionEncoderDecoderModel.from_pretrained(str(model_path), torch_dtype=torch.bfloat16).to(DEVICE).eval()
        size = self.proc.image_processor.size
        self.tw, self.th = size["width"], size["height"]
        self.enc_batch = enc_batch
        self.dec_batch = dec_batch
        self.tok_budget = 6000
        self.t_enc = 0.0
        self.t_dec = 0.0
        self.n_enc = 0
        self.n_dec = 0

    def pixel(self, ims):
        return self.proc(images=ims, return_tensors="pt").pixel_values.to(dtype=torch.bfloat16, device=DEVICE)

    @torch.no_grad()
    def encode(self, ims: list[Image.Image]) -> torch.Tensor:
        synchronize()
        t0 = time.time()
        outs = []
        for i in range(0, len(ims), self.enc_batch):
            px = self.pixel(ims[i:i + self.enc_batch])
            with torch.autocast(DEVICE, dtype=torch.bfloat16):
                outs.append(self.model.encoder(pixel_values=px).last_hidden_state)
        synchronize()
        self.t_enc += time.time() - t0
        self.n_enc += len(ims)
        return torch.cat(outs) if outs else None

    @torch.no_grad()
    def score(self, enc: torch.Tensor, items: list[tuple[int, str, int, int]]) -> list[float]:
        """items: (line index into enc, prefix text ending with the surname, c0, c1). Returns sum of surname-token logp."""
        if not items:
            return []
        synchronize()
        t0 = time.time()
        res = [0.0] * len(items)
        order = sorted(range(len(items)), key=lambda i: len(items[i][1]))
        batches, cur = [], []
        for i in order:  # token budget per batch (long prefixes -> smaller batch)
            cur.append(i)
            if len(cur) >= self.dec_batch or len(cur) * (len(items[i][1]) // 2 + 4) > self.tok_budget:
                batches.append(cur)
                cur = []
        if cur:
            batches.append(cur)
        start_id = self.model.config.decoder_start_token_id
        pad_id = self.model.config.pad_token_id
        for idx in batches:
            texts = [items[i][1] for i in idx]
            enc_t = self.tok(texts, padding=True, truncation=True, max_length=96, return_tensors="pt", return_offsets_mapping=True)
            offs = enc_t.pop("offset_mapping")
            labels = enc_t.input_ids.masked_fill(enc_t.attention_mask == 0, -100)
            dec_in = torch.full_like(labels, pad_id)
            dec_in[:, 1:] = labels[:, :-1].masked_fill(labels[:, :-1] == -100, pad_id)
            dec_in[:, 0] = start_id
            sel = torch.zeros(labels.shape, dtype=torch.bool)
            for r, i in enumerate(idx):
                _li, _p, c0, c1 = items[i]
                o = offs[r]
                sel[r] = (o[:, 1] > o[:, 0]) & ~((o[:, 1] <= c0) | (o[:, 0] >= c1))
            # only positions that carry a surname token are needed
            lines_idx = torch.tensor([items[i][0] for i in idx], device=DEVICE)
            hs = enc.index_select(0, lines_idx)
            with torch.autocast(DEVICE, dtype=torch.bfloat16):
                logits = self.model(encoder_outputs=BaseModelOutput(last_hidden_state=hs), decoder_input_ids=dec_in.to(DEVICE)).logits
            selc = sel.to(DEVICE)
            lg = logits[selc].float()  # n_sel x V
            tg = labels.to(DEVICE)[selc]
            ll = lg.gather(-1, tg.unsqueeze(-1)).squeeze(-1) - torch.logsumexp(lg, -1)
            rowid = torch.arange(labels.shape[0], device=DEVICE).unsqueeze(1).expand_as(labels)[selc]
            sums = torch.zeros(labels.shape[0], device=DEVICE).index_add_(0, rowid, ll).cpu().tolist()
            for r, i in enumerate(idx):
                res[i] = sums[r]
        synchronize()
        self.t_dec += time.time() - t0
        self.n_dec += len(items)
        return res
