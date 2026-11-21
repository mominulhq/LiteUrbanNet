"""Efficiency benchmark: parameters, FLOPs, latency, throughput and peak memory,
per model x input scale x precision, on the CURRENT machine.

    python benchmark.py --tag t4                      # Kaggle T4: GPU fp32 + fp16
    python benchmark.py --tag laptop --cpu            # also CPU (fp32) timing

Protocol (stated in the paper):
  * batch 1, random weights (speed does not depend on weight values), eval mode;
  * the timed function is exactly the inference path used for the accuracy
    numbers: whole-image forward at the input scale (sliding windows only above
    --window, default 2048, i.e. never used in the paper), and,
    for '_e2e', bilinear upsampling of the logits to the native tile size plus
    the arg-max;
  * --warmup untimed passes, then --iters timed passes with CUDA synchronisation;
    median and inter-quartile range are reported; FPS = 1000 / median ms;
  * FLOPs from torch.utils.flop_counter (conv/matmul/attention; 1 MAC = 2 FLOPs),
    counted on the same path;
  * peak memory = torch.cuda.max_memory_allocated during the timed passes;
  * GPU memory is capped at --mem-frac of the card (torch per-process fraction), so an
    input that does not fit raises OOM and is recorded as {"oom": true} ("exceeds VRAM")
    instead of spilling into shared system memory (Windows/WDDM), which gives invalid
    timings;
  * every finished row is written at once to <out>.partial.json; a re-run resumes from it.
Close other GPU programs first; the script records the GPU, driver and versions.
"""
import json
import argparse
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.flop_counter import FlopCounterMode

from lun.evaluation import make_logit_fn
from lun.experiments import BENCHMARK_MODELS
from lun.models import MODELS, build_model, count_params
from lun.runner import out_root
from lun.utils import env_info, has_cuda, set_seed, write_json


def time_fn(fn, x, dev, iters, warmup):
    with torch.no_grad():
        for _ in range(warmup):
            fn(x)
        if dev.type == "cuda":
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        ts = []
        for _ in range(iters):
            t = time.perf_counter()
            fn(x)
            if dev.type == "cuda":
                torch.cuda.synchronize()
            ts.append((time.perf_counter() - t) * 1e3)
    ts = np.array(ts)
    r = {"median_ms": float(np.median(ts)), "p25_ms": float(np.percentile(ts, 25)),
         "p75_ms": float(np.percentile(ts, 75)), "fps": float(1000.0 / np.median(ts)), "iters": iters}
    if dev.type == "cuda":
        r["peak_mem_mb"] = torch.cuda.max_memory_allocated() / 2**20
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=BENCHMARK_MODELS, choices=list(MODELS))
    ap.add_argument("--scales", nargs="+", type=int, default=[512, 1024, 2048])
    ap.add_argument("--native", type=int, default=2448, help="native tile side for the e2e timing")
    ap.add_argument("--num-classes", type=int, default=7)
    ap.add_argument("--window", type=int, default=2048, help="must equal train.py --window")
    ap.add_argument("--warmup", type=int, default=30)
    ap.add_argument("--iters", type=int, default=200)
    ap.add_argument("--precisions", nargs="+", default=["fp32", "fp16"], choices=["fp32", "fp16"])
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--cpu-scales", nargs="+", type=int, default=[512])
    ap.add_argument("--cpu-iters", type=int, default=20)
    ap.add_argument("--cpu-threads", type=int, default=0, help="0 = torch default")
    ap.add_argument("--channels-last", action="store_true")
    ap.add_argument("--tag", required=True, help="device label used in the output file name, e.g. t4")
    ap.add_argument("--mem-frac", type=float, default=0.94,
                    help="cap on the fraction of GPU memory (OOM instead of shared-memory spill)")
    ap.add_argument("--out")
    a = ap.parse_args()
    set_seed(0)
    if a.cpu_threads:
        torch.set_num_threads(a.cpu_threads)
    gpu = has_cuda()
    if gpu:
        torch.cuda.set_per_process_memory_fraction(a.mem_frac)
    dst = out_root(a.out) / "outputs" / f"benchmark_{a.tag}.json"
    part = dst.with_suffix(".partial.json")
    rows = json.loads(part.read_text())["rows"] if part.exists() else []
    done = {(r["model"], r["scale"]) for r in rows}
    if done:
        print(f"resuming: {len(done)} rows already in {part}", flush=True)
    for key in a.models:
        if all((key, s) in done for s in a.scales):
            continue
        model = build_model(key, a.num_classes, pretrained=False).eval()
        params = count_params(model)
        for s in a.scales:
            if (key, s) in done:
                continue
            window = a.window if s > a.window else None
            row = {"model": key, "label": MODELS[key].label, "family": MODELS[key].family, "scale": s,
                   "params": params, "window": window}
            devs = [torch.device("cuda")] if gpu else []
            if a.cpu and s in a.cpu_scales:
                devs.append(torch.device("cpu"))
            for dev in devs:
                m = model.to(dev)
                if a.channels_last:
                    m = m.to(memory_format=torch.channels_last)
                x = torch.randn(1, 3, s, s, device=dev)
                for p in (a.precisions if dev.type == "cuda" else ["fp32"]):
                    fwd = make_logit_fn(m, amp=(p == "fp16"), window=window)

                    def e2e(z, fwd=fwd):
                        lo = F.interpolate(fwd(z), size=(a.native, a.native), mode="bilinear", align_corners=False)
                        return lo.argmax(1)
                    tag = f"{dev.type}_{p}"
                    try:
                        if "gflops" not in row:
                            with FlopCounterMode(display=False) as fc, torch.no_grad():
                                fwd(x)
                            row["gflops"] = fc.get_total_flops() / 1e9
                        it = a.iters if dev.type == "cuda" else a.cpu_iters
                        wu = a.warmup if dev.type == "cuda" else 3
                        row[tag] = time_fn(fwd, x, dev, it, wu)
                        row[tag + "_e2e"] = time_fn(e2e, x, dev, it, wu)
                    except torch.cuda.OutOfMemoryError:
                        row[tag] = {"oom": True, "mem_frac": a.mem_frac}
                        torch.cuda.empty_cache()
                model = m.cpu()
                if dev.type == "cuda":
                    torch.cuda.empty_cache()
            rows.append(row)
            write_json(part, {"env": env_info(), "args": vars(a), "rows": rows})
            g = row.get("cuda_fp16", {})
            print(f"{key:20s} {s:5d}px {params / 1e6:6.2f}M {row.get('gflops', float('nan')):8.1f} GFLOPs "
                  f"fp16 {g.get('median_ms', float('nan')):7.2f} ms {g.get('fps', float('nan')):7.1f} FPS", flush=True)
        del model
    write_json(dst, {"env": env_info(), "args": vars(a), "rows": rows})
    part.unlink(missing_ok=True)
    print("wrote", dst)


if __name__ == "__main__":
    main()
