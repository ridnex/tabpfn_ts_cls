"""Job 5: real-data gate on the early student checkpoint of the full distillation run.

    python scripts/distill_gate.py --run distill_s2 --cancel <train_job>,<raindrop_job>

Waits for runs/<run>/probe.ckpt (written at the first validation after `probe_after_s`
of training), then on the Raindrop protocol, split 1, interval K512 x 8 members:
    teacher (TabPFN-3) and student (probe.ckpt) on P12 and P19 -> AUROC / AUPRC
    Stage 2 time, teacher vs student: profile_stages.py `rows` on P19 with 10k context
PASS: student AUROC >= teacher - 0.005 and AUPRC >= teacher - 0.015 on both datasets,
      and Stage 2 >= --min-speedup x faster.
Report only: nothing is cancelled unless --enforce is given (then FAIL scancels the --cancel jobs).
With --ckpt: no wait, evaluates that checkpoint. Writes results/distill_<tag>.json and runs/<run>/GATE_PASSED or GATE_FAILED.
"""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable


def sh(cmd: list[str]) -> None:
    print("$ " + " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, cwd=ROOT)


def last_row(csv_path: Path, method: str) -> dict:
    rows = [r for r in csv.DictReader(open(csv_path)) if r["method"] == method and r["split"] == "1"]
    return rows[-1]


def stage2_seconds(student: str | None) -> float:
    note = f"student={student}" if student else ""
    rows = [r for r in csv.DictReader(open(ROOT / "results/profile_stages.csv"))
            if r["exp"] == "rows" and r["part"] == "s2" and r["n_train"] == "10000"
            and (r.get("notes") or "") == note]
    return float(rows[-1]["seconds"])


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--run", default="distill_s2")
    p.add_argument("--cancel", default="", help="comma-separated Slurm job ids to cancel on FAIL")
    p.add_argument("--wait-h", type=float, default=10.0)
    p.add_argument("--enforce", action="store_true", help="on FAIL, scancel the --cancel jobs")
    p.add_argument("--train-job", default="", help="training job id: stop waiting if it ends")
    p.add_argument("--min-speedup", type=float, default=2.0)
    p.add_argument("--d-auroc", type=float, default=-0.005)
    p.add_argument("--d-auprc", type=float, default=-0.015)
    p.add_argument("--ckpt", default=None, help="evaluate this checkpoint now (no probe wait)")
    p.add_argument("--tag", default="gate", help="result tags <tag>_teacher / <tag>_student")
    args = p.parse_args()
    run = ROOT / "runs" / args.run
    for f in ("GATE_PASSED", "GATE_FAILED"):
        (run / f).unlink(missing_ok=True)
    ckpt = Path(args.ckpt) if args.ckpt else run / "probe.ckpt"
    res: dict = {"run": args.run, "ckpt": str(ckpt)}
    out_json = ROOT / "results" / f"distill_{args.tag}.json"

    def finish(passed: bool, why: str) -> int:
        res.update(passed=passed, reason=why)
        out_json.write_text(json.dumps(res, indent=2))
        (run / ("GATE_PASSED" if passed else "GATE_FAILED")).write_text(why + "\n")
        print(f"[{'PASS' if passed else 'FAIL'}] {why}", flush=True)
        if not passed and args.cancel and args.enforce:
            subprocess.run(["scancel", *args.cancel.replace(":", ",").split(",")], check=False)
            print(f"[cancel] {args.cancel}", flush=True)
        return 0

    t0 = time.monotonic()
    while not ckpt.exists():
        if time.monotonic() - t0 > args.wait_h * 3600:
            return finish(False, f"no probe.ckpt after {args.wait_h} h")
        if (run / "FAILED").exists():
            return finish(False, "training run failed")
        if args.train_job:
            q = subprocess.run(["squeue", "-h", "-j", args.train_job], capture_output=True, text=True)
            if not q.stdout.strip() and not ckpt.exists():  # finished, cancelled or unknown
                return finish(False, f"training job {args.train_job} ended without probe.ckpt")
        time.sleep(60)
    if args.ckpt:
        probe = ckpt
    else:
        time.sleep(30)  # let the writer finish
        probe = run / "probe_gate.ckpt"  # frozen copy: the run keeps writing its own files
        probe.write_bytes(ckpt.read_bytes())

    for tag, extra in ((f"{args.tag}_teacher", []), (f"{args.tag}_student", ["--student", str(probe)])):
        sh([PY, "scripts/eval_raindrop_p12.py", "--method", "interval", "--split", "1",
            "--tag", tag, *extra])
        sh([PY, "scripts/eval_raindrop.py", "--dataset", "P19", "--method", "interval", "--split", "1",
            "--tag", tag, *extra])
        sh([PY, "scripts/profile_stages.py", "--exps", "rows", "--rows", "10000", *extra])
    ok, why = True, []
    for ds, f in (("P12", "raindrop_p12.csv"), ("P19", "raindrop_p19.csv")):
        t = last_row(ROOT / "results" / f, f"interval_{args.tag}_teacher")
        s = last_row(ROOT / "results" / f, f"interval_{args.tag}_student")
        da, dp = float(s["auroc"]) - float(t["auroc"]), float(s["auprc"]) - float(t["auprc"])
        res[ds] = {"teacher": {k: float(t[k]) for k in ("auroc", "auprc", "total_time")},
                   "student": {k: float(s[k]) for k in ("auroc", "auprc", "total_time")},
                   "d_auroc": da, "d_auprc": dp}
        print(f"[{ds}] AUROC {float(t['auroc']):.4f} -> {float(s['auroc']):.4f} ({da:+.4f})   "
              f"AUPRC {float(t['auprc']):.4f} -> {float(s['auprc']):.4f} ({dp:+.4f})", flush=True)
        if da < args.d_auroc or dp < args.d_auprc:
            ok = False
            why.append(f"{ds} dAUROC {da:+.4f} dAUPRC {dp:+.4f}")
    s2t, s2s = stage2_seconds(None), stage2_seconds(str(probe))
    res["stage2_s"] = {"teacher": s2t, "student": s2s, "speedup": s2t / s2s}
    print(f"[stage2] {s2t:.1f}s -> {s2s:.1f}s ({s2t / s2s:.2f}x)", flush=True)
    if s2t / s2s < args.min_speedup:
        ok = False
        why.append(f"Stage 2 speedup {s2t / s2s:.2f}x < {args.min_speedup}")
    return finish(ok, "; ".join(why) if why else "student within tolerance and faster")


if __name__ == "__main__":
    raise SystemExit(main())
