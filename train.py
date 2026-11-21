"""Train one run; select the checkpoint on VALIDATION mIoU (native resolution); test once.

    python train.py --dataset deepglobe --model liteurbannet --seed 42
    python train.py --dataset loveda --model unet_r50 --seed 42 --domain urban --steps 28300
    python train.py --dataset deepglobe --model liteurbannet --seed 42 --scale 2048 --crop 512

Resumable: a checkpoint (last.pt) is written after every epoch. If the process is
stopped, or exits because --deadline is near (exit code 3), the same command
continues where it left off. A run is complete when test_metrics.json exists.
"""
import argparse
import math
import random
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from lun.data import SegTiles, class_weights, filter_domain, resolve_root
from lun.evaluation import evaluate, make_logit_fn
from lun.experiments import EPOCHS, Job
from lun.losses import LOSSES, SegLoss
from lun.models import MODELS, build_model, count_params
from lun.runner import device, eval_loader, load_meta, out_root, run_dir
from lun.utils import env_info, seed_worker, set_seed, write_json

PAUSED = 3


def parse():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True, choices=["deepglobe", "loveda"])
    ap.add_argument("--model", required=True, choices=list(MODELS))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--scale", type=int, default=512, help="longer side of the network input")
    ap.add_argument("--crop", type=int, default=512, help="training crop from the scaled image")
    ap.add_argument("--loss", choices=LOSSES, default="hybrid")
    ap.add_argument("--domain", choices=["all", "urban", "rural"], default="all", help="LoveDA training domain")
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--steps", type=int, help="optimiser-step budget (overrides --epochs)")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--min-lr", type=float, default=1e-6)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--warmup-epochs", type=float, default=1.0)
    ap.add_argument("--grad-clip", type=float, default=5.0)
    ap.add_argument("--no-amp", action="store_true", help="disable fp16 autocast (default: on for CUDA)")
    ap.add_argument("--deterministic", action="store_true")
    ap.add_argument("--window", type=int, default=2048,
                    help="whole-image inference up to this size; sliding windows only above it (memory guard)")
    ap.add_argument("--eval-batch", type=int, default=4)
    ap.add_argument("--boundary-frac", type=float, default=0.01, help="Boundary IoU band = frac x diagonal (test only)")
    ap.add_argument("--ece-pixels", type=int, default=20000, help="pixels per test tile for calibration")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--cache-dir", help="optional cache of decoded/resized arrays")
    ap.add_argument("--data-root")
    ap.add_argument("--out")
    ap.add_argument("--deadline", type=float, default=0, help="unix time; pause cleanly before it")
    ap.add_argument("--force", action="store_true", help="delete an existing run and start again")
    # smoke-test switches (never used for reported runs; recorded in config.json)
    ap.add_argument("--no-pretrained", action="store_true")
    ap.add_argument("--max-train", type=int, default=0)
    ap.add_argument("--max-eval", type=int, default=0)
    ap.add_argument("--smoke-epochs", type=int, default=0, help="override the epoch count WITHOUT renaming the run")
    return ap.parse_args()


def is_smoke(a) -> bool:
    return bool(a.no_pretrained or a.max_train or a.max_eval or a.smoke_epochs)


def lr_lambda(total: int, warmup: int, ratio: float):
    def f(step: int) -> float:
        if step < warmup:
            return (step + 1) / warmup
        t = (step - warmup) / max(1, total - warmup)
        return ratio + (1 - ratio) * 0.5 * (1 + math.cos(math.pi * min(t, 1.0)))
    return f


def main():
    a = parse()
    job = Job(a.dataset, a.model, a.seed, a.scale, a.crop, a.loss, a.domain, a.epochs, a.steps)
    out = out_root(a.out)
    run = run_dir(out, a.dataset, job.name, a.seed)
    if a.force and run.exists():
        import shutil
        shutil.rmtree(run)
    if (run / "test_metrics.json").exists():
        print(f"[skip] {run} complete")
        return 0
    run.mkdir(parents=True, exist_ok=True)

    dev = device()
    amp = (not a.no_amp) and dev.type == "cuda"
    set_seed(a.seed, a.deterministic)
    meta = load_meta(a.dataset, out)
    root = resolve_root(a.dataset, a.data_root)
    tr_ids = filter_domain(meta, meta["train"], a.domain)
    va_ids = filter_domain(meta, meta["val"], a.domain)          # select on the SOURCE domain only
    te_ids = list(meta["test"])                                  # all test tiles; per-domain scores reported
    if a.max_train:
        tr_ids = tr_ids[:a.max_train]
    if a.max_eval:
        va_ids, te_ids = va_ids[:a.max_eval], te_ids[:a.max_eval]
    if len(tr_ids) < a.batch_size:
        raise SystemExit("fewer training tiles than one batch")
    if a.scale > 1024:          # whole-image inference at 2048 px: one tile per batch (memory)
        a.eval_batch = 1

    spe = len(tr_ids) // a.batch_size                           # drop_last=True
    epochs = math.ceil(a.steps / spe) if a.steps else (a.epochs or EPOCHS[a.dataset])
    if a.smoke_epochs:
        epochs = a.smoke_epochs
    total = epochs * spe
    cache = a.cache_dir and __import__("pathlib").Path(a.cache_dir)

    g = torch.Generator()
    g.manual_seed(a.seed)
    tr = DataLoader(SegTiles(meta, tr_ids, root, a.scale, train=True, crop=a.crop, cache_dir=cache),
                    batch_size=a.batch_size, shuffle=True, drop_last=True, num_workers=a.workers,
                    pin_memory=dev.type == "cuda", generator=g, worker_init_fn=seed_worker,
                    persistent_workers=a.workers > 0)
    va = eval_loader(meta, va_ids, a.dataset, a.scale, a.eval_batch, a.workers, a.data_root, cache)

    model = build_model(a.model, meta["num_classes"], pretrained=not a.no_pretrained).to(dev)
    n_params = count_params(model)
    weights = class_weights(meta, tr_ids)
    crit = SegLoss(torch.tensor(weights, dtype=torch.float32, device=dev), meta["ignore_index"], a.loss)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.weight_decay)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lr_lambda(total, int(round(a.warmup_epochs * spe)), a.min_lr / a.lr))
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    window = a.window if a.scale > a.window else None

    start_ep, best, best_ep, history_s = 1, -1.0, 0, []
    ck = run / "last.pt"
    if ck.exists():                                            # resume
        s = torch.load(ck, map_location="cpu", weights_only=False)   # own file; RNG states must stay on CPU
        model.load_state_dict(s["model"])
        opt.load_state_dict(s["opt"])
        sched.load_state_dict(s["sched"])
        scaler.load_state_dict(s["scaler"])
        g.set_state(s["loader_gen"])
        torch.set_rng_state(s["torch_rng"])
        if dev.type == "cuda" and s.get("cuda_rng") is not None:
            torch.cuda.set_rng_state(s["cuda_rng"])
        np.random.set_state(s["np_rng"])
        random.setstate(s["py_rng"])
        start_ep, best, best_ep, history_s = s["epoch"] + 1, s["best"], s["best_ep"], s["epoch_seconds"]
        print(f"[resume] {run} from epoch {start_ep}")
    else:
        write_json(run / "config.json", {
            **vars(a), "job": job.to_dict(), "run_name": job.name, "epochs_resolved": epochs,
            "steps_per_epoch": spe, "total_steps": total, "amp": amp, "params": n_params,
            "num_classes": meta["num_classes"], "class_weights": weights, "n_train": len(tr_ids),
            "n_val": len(va_ids), "n_test": len(te_ids), "split_method": meta["split_method"],
            "selection": "best validation mIoU at native resolution, evaluated after every epoch",
            "env": env_info()})
        (run / "train_log.csv").write_text("epoch,step,train_loss,val_mIoU,val_OA,lr,seconds,peak_mem_mb\n")

    t_run = time.time()
    for ep in range(start_ep, epochs + 1):
        if a.deadline and history_s and time.time() + 1.3 * np.mean(history_s) > a.deadline:
            print(f"[pause] deadline near; resume later from epoch {ep}")
            return PAUSED
        t0 = time.time()
        if dev.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        model.train()
        tot, n = 0.0, 0
        for x, y, _ in tr:
            x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(dev.type, enabled=amp):
                out = model(x)
            loss = crit(out, y)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), a.grad_clip)
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot += loss.item()
            n += 1
        model.eval()
        vres = evaluate(make_logit_fn(model, amp, window), va, dev, meta, per_tile=False)
        vs = vres.summary()
        peak = torch.cuda.max_memory_allocated() / 2**20 if dev.type == "cuda" else 0.0
        mark = ""
        if vs["mIoU"] > best:
            best, best_ep, mark = vs["mIoU"], ep, " *"
            torch.save(model.state_dict(), run / "best.pt")
        dt = time.time() - t0
        history_s.append(dt)
        with open(run / "train_log.csv", "a") as f:
            f.write(f"{ep},{ep * spe},{tot / max(n, 1):.6f},{vs['mIoU']:.6f},{vs['OA']:.6f},"
                    f"{opt.param_groups[0]['lr']:.3e},{dt:.1f},{peak:.0f}\n")
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "scaler": scaler.state_dict(), "loader_gen": g.get_state(), "torch_rng": torch.get_rng_state(),
                    "cuda_rng": torch.cuda.get_rng_state() if dev.type == "cuda" else None,
                    "np_rng": np.random.get_state(), "py_rng": random.getstate(),
                    "epoch": ep, "best": best, "best_ep": best_ep, "epoch_seconds": history_s}, ck)
        print(f"{a.dataset} {job.name} s{a.seed} E{ep:3d}/{epochs} loss {tot / max(n, 1):.4f} "
              f"val mIoU {vs['mIoU']:.4f}{mark} ({dt:.0f}s)", flush=True)

    # ---------------------------------------------------------------- test (once)
    if a.deadline and time.time() + 3 * np.mean(history_s or [60]) > a.deadline:
        print("[pause] not enough time left for the test evaluation; resume to run it")
        return PAUSED
    state = torch.load(run / "best.pt", map_location=dev, weights_only=True)
    model.load_state_dict(state)
    model.eval()
    te = eval_loader(meta, te_ids, a.dataset, a.scale, a.eval_batch, a.workers, a.data_root, cache)
    t0 = time.time()
    res = evaluate(make_logit_fn(model, amp, window), te, dev, meta, per_tile=True,
                   boundary_frac=a.boundary_frac, ece_pixels=a.ece_pixels, ece_seed=a.seed)
    summ = res.summary()
    res.save_tiles(run / "test_tiles.npz")
    summ.update(job=job.to_dict(), smoke=is_smoke(a), best_epoch=best_ep, val_mIoU=best, params=n_params,
                train_seconds=float(sum(history_s)), mean_epoch_seconds=float(np.mean(history_s)),
                test_eval_seconds=time.time() - t0, session_seconds=time.time() - t_run)
    write_json(run / "test_metrics.json", summ)
    ck.unlink(missing_ok=True)                                  # optimiser state no longer needed
    print(f"TEST {job.name} s{a.seed}: mIoU {summ['mIoU']:.4f} OA {summ['OA']:.4f} "
          f"mBIoU {summ.get('mBIoU', float('nan')):.4f} ECE {summ.get('ECE', float('nan')):.4f} "
          f"(best epoch {best_ep}, val {best:.4f})")
    return 0


if __name__ == "__main__":       # required on Windows (DataLoader workers re-import this file)
    sys.exit(main())
