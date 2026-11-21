"""Run the experiment grid as a resumable queue, one job per GPU.

    python run_grid.py --list                                   # groups, run counts, estimated hours
    python run_grid.py --groups core --budget-h 11 --gpus 0 1   # Kaggle "GPU T4 x2"
    python run_grid.py --groups core epochs_check --budget-h 11 # single GPU
    python run_grid.py --groups core --dry-run                  # print what would run
    python run_grid.py --groups core -- --workers 2 --cache-dir /kaggle/working/cache

* Finished runs (test_metrics.json present) are skipped; paused runs resume.
* No job is started after the time budget; running jobs pause themselves cleanly
  (train.py --deadline) so the Kaggle session can be saved before its 12 h limit.
* Order: the priority order of lun/experiments.py (seed-major inside each group), so
  an unfinished grid is always a balanced comparison.
* Logs: <out>/logs/<dataset>__<run>__s<seed>.log; failures: <out>/logs/failed.json.
"""
import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

from lun.experiments import GROUPS, PRIORITY, all_jobs, estimate_hours
from lun.runner import out_root, run_dir
from lun.utils import write_json

HERE = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--groups", nargs="+", default=["core"], choices=list(GROUPS))
    ap.add_argument("--gpus", nargs="+", default=["0"], help="GPU ids; one concurrent job per id")
    ap.add_argument("--budget-h", type=float, default=11.0, help="stop starting jobs after this many hours")
    ap.add_argument("--reserve-min", type=float, default=25.0, help="minutes kept free at the end (saving outputs)")
    ap.add_argument("--out")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("passthrough", nargs=argparse.REMAINDER, help="after '--': extra train.py arguments")
    a = ap.parse_args()
    out = out_root(a.out)
    extra = [x for x in a.passthrough if x != "--"]
    if a.out:
        extra += ["--out", a.out]

    if a.list:
        tot_runs, tot_h = 0, 0.0
        for g in PRIORITY:
            jobs = GROUPS[g]
            done = sum((run_dir(out, j.dataset, j.name, j.seed) / "test_metrics.json").exists() for j in jobs)
            h = estimate_hours(jobs)
            tot_runs, tot_h = tot_runs + len(jobs), tot_h + h
            print(f"{g:14s} {len(jobs):3d} runs  done {done:3d}  ~{h:5.1f} GPU-h (estimate)")
        print(f"{'all':14s} {tot_runs:3d} runs            ~{tot_h:5.1f} GPU-h (estimate; groups share no runs)")
        return

    jobs = [j for j in all_jobs(a.groups)
            if not (run_dir(out, j.dataset, j.name, j.seed) / "test_metrics.json").exists()]
    print(f"{len(jobs)} unfinished jobs in {a.groups}; ~{estimate_hours(jobs):.1f} GPU-h (estimate)")
    if a.dry_run:
        for j in jobs:
            print("  ", j.dataset, j.name, j.seed)
        return

    t0 = time.time()
    deadline = t0 + a.budget_h * 3600 - a.reserve_min * 60
    logs = out / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    running: dict[str, tuple] = {}          # gpu -> (proc, job, logfile)
    failed, finished, paused = [], [], []
    queue = list(jobs)
    while queue or running:
        for gpu in a.gpus:                 # start jobs on free GPUs
            if gpu in running or not queue:
                continue
            if time.time() > deadline - 15 * 60:
                queue.clear()
                break
            job = queue.pop(0)
            lf = open(logs / f"{job.dataset}__{job.name}__s{job.seed}.log", "a")
            env = {**os.environ, "CUDA_VISIBLE_DEVICES": gpu, "PYTHONUNBUFFERED": "1"}
            cmd = [sys.executable, str(HERE / "train.py"), *job.as_args(), "--deadline", str(deadline), *extra]
            print(f"[gpu {gpu}] start {job.dataset} {job.name} s{job.seed}", flush=True)
            running[gpu] = (subprocess.Popen(cmd, cwd=HERE, env=env, stdout=lf, stderr=subprocess.STDOUT), job, lf)
        for gpu, (proc, job, lf) in list(running.items()):
            rc = proc.poll()
            if rc is None:
                continue
            lf.close()
            del running[gpu]
            tag = f"{job.dataset} {job.name} s{job.seed}"
            if rc == 0:
                finished.append(tag)
                print(f"[gpu {gpu}] done  {tag}", flush=True)
            elif rc == 3:
                paused.append(tag)
                print(f"[gpu {gpu}] paused {tag} (resumes next session)", flush=True)
            else:
                failed.append({"job": job.to_dict(), "exit_code": rc})
                print(f"[gpu {gpu}] FAILED {tag} (exit {rc}); see its log", flush=True)
        time.sleep(10)
    write_json(logs / "failed.json", failed)
    print(f"\nsession: {len(finished)} finished, {len(paused)} paused, {len(failed)} failed, "
          f"{(time.time() - t0) / 3600:.2f} h")


if __name__ == "__main__":
    main()
