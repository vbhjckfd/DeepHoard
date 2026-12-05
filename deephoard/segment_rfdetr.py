#!/usr/bin/env python3
"""Text-line detection with Kansallisarkisto/rfdetr-textline-textregion-detection-2xl through nafrec.

Runs in the RF-DETR environment (nafrec, rfdetr), not in the main one; search.py --segmenter rfdetr starts it as a
subprocess. Standalone on purpose: it imports nothing from the deephoard package. Writes the boxes format the
search reads:
    {"image": name, "lines": [{"bbox": [x0, y0, x1, y1], "conf": c}]}

    <rfdetr python> -X utf8 segment_rfdetr.py --pages <dir> --out boxes.jsonl [--ckpt checkpoint_best_total.pth]
Resumable (images already in --out are skipped). Prints GPU (model) and CPU (polygon post-processing) seconds per
image. Without --ckpt: DEEPHOARD_RFDETR_CKPT, else the newest snapshot in the Hugging Face cache.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys
import time
from pathlib import Path

HF_REPO = "models--Kansallisarkisto--rfdetr-textline-textregion-detection-2xl"


def default_ckpt() -> str | None:
    if os.environ.get("DEEPHOARD_RFDETR_CKPT"):
        return os.environ["DEEPHOARD_RFDETR_CKPT"]
    if os.environ.get("HF_HUB_CACHE"):
        hub = Path(os.environ["HF_HUB_CACHE"])
    else:
        hub = Path(os.environ.get("HF_HOME") or Path.home() / ".cache" / "huggingface") / "hub"
    found = sorted(glob.glob(str(hub / HF_REPO / "snapshots" / "*" / "checkpoint_best_total.pth")))
    return found[-1] if found else None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pages", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--ckpt", default=None, help="RF-DETR checkpoint (checkpoint_best_total.pth)")
    ap.add_argument("--frames-from", type=Path, default=None, help="only panels of the frames in this jsonl ({\"frame\": ...} rows)")
    ap.add_argument("--max-size", type=int, default=768)
    ap.add_argument("--conf", type=float, default=0.15)
    ap.add_argument("--fp16", action="store_true")
    ap.add_argument("--mem", type=float, default=0.35, help="share of GPU memory this process may use (CUDA only)")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    ckpt = a.ckpt or default_ckpt()
    if not ckpt or not Path(ckpt).exists():
        sys.exit("RF-DETR checkpoint not found: pass --ckpt or set DEEPHOARD_RFDETR_CKPT "
                 "(or download Kansallisarkisto/rfdetr-textline-textregion-detection-2xl into the Hugging Face cache)")
    import torch
    # same rule as deephoard/device.py (this script imports nothing from the package): gpu = CUDA, else MPS; the CPU
    # only when asked for
    want = (os.environ.get("DEEPHOARD_DEVICE") or "gpu").strip().lower()
    cuda, mps = torch.cuda.is_available(), torch.backends.mps.is_available()
    if want not in ("gpu", "cuda", "mps", "cpu"):
        sys.exit(f"DEEPHOARD_DEVICE={want!r}: expected one of gpu, cuda, mps, cpu")
    if want == "cpu":
        dev = "cpu"
    elif want in ("gpu", "cuda") and cuda:
        dev = "cuda"
    elif want in ("gpu", "mps") and mps:
        dev = "mps"
    else:
        sys.exit(f"DEEPHOARD_DEVICE={want}: not available here (CUDA {'yes' if cuda else 'no'}, MPS {'yes' if mps else 'no'}). "
                 "Check the torch build and the driver, or set DEEPHOARD_DEVICE=cpu to run on the CPU (slow).")
    sync = torch.cuda.synchronize if dev == "cuda" else torch.mps.synchronize if dev == "mps" else (lambda: None)
    if dev == "cuda":
        torch.cuda.set_per_process_memory_fraction(a.mem)
    from nafrec.seg_inference import load_rfdetr_model, masks_to_polygons, predict_masks
    ims = sorted(p.name for p in a.pages.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".tif", ".tiff"))
    if a.frames_from:
        frames = {json.loads(l)["frame"] for l in a.frames_from.open(encoding="utf-8") if l.strip()}
        ims = [i for i in ims if re.sub(r"_[LR]$", "", Path(i).stem) in frames]
    done = set()
    if a.out.exists():
        done = {json.loads(l)["image"] for l in a.out.open(encoding="utf-8") if l.strip()}
    ims = [i for i in ims if i not in done]
    if a.limit:
        ims = ims[:a.limit]
    if not ims:
        print(f"all images already segmented: {a.out}", flush=True)
        return
    import warnings
    # rf-detr traces the model once at load; the tracer's notes about Python branches are expected
    warnings.filterwarnings("ignore", category=torch.jit.TracerWarning)
    warnings.filterwarnings("ignore", message="`is_gradient_checkpointing` is deprecated")
    t0 = time.time()
    model = load_rfdetr_model(ckpt, device=dev, batch_size=1, fp16=a.fp16)
    t_load = time.time() - t0
    # warm-up (compilation) on the first image, not timed
    if ims:
        predict_masks(model, str(a.pages / ims[0]), max_size=a.max_size, confidence_threshold=a.conf)
    print(f"model {Path(ckpt).name} loaded in {t_load:.0f}s; {len(ims)} images to do", flush=True)
    tg = tc = 0.0
    n_lines = 0
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open("a", encoding="utf-8") as fh:
        for k, im in enumerate(ims, 1):
            sync()
            t1 = time.time()
            lm, lc, rm, rc, shape = predict_masks(model, str(a.pages / im), max_size=a.max_size, confidence_threshold=a.conf)
            sync()
            t2 = time.time()
            lp, lconf, lbox, *_ = masks_to_polygons(lm, lc, rm, rc, shape)
            t3 = time.time()
            tg += t2 - t1
            tc += t3 - t2
            lines = []
            for bb, c in zip(lbox, lconf):
                x0, y0, x1, y1 = (int(round(float(v))) for v in bb)
                lines.append({"bbox": [x0, y0, x1, y1], "conf": round(float(c), 3)})
            lines.sort(key=lambda l: (l["bbox"][1] + l["bbox"][3], l["bbox"][0]))
            n_lines += len(lines)
            fh.write(json.dumps({"image": im, "lines": lines}) + "\n")
            if k % 20 == 0:
                fh.flush()
                print(f"{k}/{len(ims)} gpu {tg / k:.3f} s/img cpu {tc / k:.3f} s/img lines/img {n_lines / k:.1f}", flush=True)
    n = max(1, len(ims))
    stat = {"images": len(ims), "gpu_s_per_image": round(tg / n, 3), "cpu_post_s_per_image": round(tc / n, 3),
            "lines_per_image": round(n_lines / n, 1), "max_size": a.max_size, "fp16": a.fp16, "load_s": round(t_load, 1)}
    print(json.dumps(stat), flush=True)
    a.out.with_suffix(".stat.json").write_text(json.dumps(stat, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
