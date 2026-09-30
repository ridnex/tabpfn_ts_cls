"""Submit the full experiment only after successful smoke verification."""
import json
import argparse
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
manifest = ROOT / "runs" / "parallel_jobs.json"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify-job", help="Successful final verification required before jobs start")
    args = parser.parse_args()
    if not (ROOT / "runs/parallel_smoke/PASSED").exists():
        raise RuntimeError("Smoke checks must pass before full submission")
    if manifest.exists():
        raise FileExistsError(f"Experiment already submitted: {manifest}")
    jobs = {}
    def submit(name, *args):
        result = subprocess.run(["sbatch", "--parsable", "--kill-on-invalid-dep=yes", *args],
                                cwd=ROOT, check=True, text=True, capture_output=True)
        job = result.stdout.strip().split(";")[0]
        if not job.isdigit():
            raise RuntimeError(result.stdout)
        jobs[name] = job
        manifest.write_text(json.dumps(jobs, indent=2) + "\n")
        print(f"{name}: {job}", flush=True)
        return job
    verification = [f"--dependency=afterok:{args.verify_job}"] if args.verify_job else []
    a = submit("phase_A", "--job-name=parallel-A", *verification, "scripts/parallel_train.sbatch", "configs/parallel_A.yaml")
    b = submit("phase_B", "--job-name=parallel-B", "--time=48:00:00",
               f"--dependency=afterok:{a}", "scripts/parallel_train.sbatch", "configs/parallel_B.yaml")
    eb = submit("eval_B", "--array=0-29%6", f"--dependency=afterok:{b}", "scripts/parallel_eval.sbatch", "B")


if __name__ == "__main__":
    main()
