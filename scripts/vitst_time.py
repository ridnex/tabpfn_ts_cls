"""A100 training time of ViTST (NeurIPS 2023, Leezekun/ViTST 7774e59) on Raindrop P12 / P19, split 1, authors' code + settings.

    cd /ibex/user/zharkyy/third_party_src/ViTST_run/code/Vision-Text && python .../vitst_time.py P12 [--smoke]

Runs their run_VisionTextCLS.py with the vtcls_script.sh arguments (n_splits 1) and times Trainer.train (includes their
evaluations during training) and Trainer.predict. Only changes: local paths, and load_metric -> sklearn (no internet on nodes).
Their code selects the best model on the TEST set, so the AUROC here is not a fair score. Row -> results/plm_timing.csv.
"""
import csv
import os
import runpy
import socket
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_DATASETS_OFFLINE="1", WANDB_DISABLED="true",
                  TOKENIZERS_PARALLELISM="false")
ds = sys.argv[1]
smoke = "--smoke" in sys.argv
OUT = Path(__file__).resolve().parents[1] / "results" / "plm_timing.csv"
sys.path.insert(0, os.getcwd())
import datasets  # noqa: E402
import torch  # noqa: E402
import transformers  # noqa: E402
from sklearn import metrics as M  # noqa: E402


class Metric:
    def __init__(self, n):
        self.n = n

    def compute(self, predictions, references, **k):
        f = {"accuracy": M.accuracy_score, "precision": M.precision_score, "recall": M.recall_score, "f1": M.f1_score}[self.n]
        return {self.n: f(references, predictions, **({} if self.n == "accuracy" else dict(zero_division=0, **k)))}


datasets.load_metric = Metric
if smoke:
    import load_data
    from datasets import Dataset, Image
    orig = load_data.load_image

    def few(P, y, *a):                       # only records whose picture exists, 8 of them, both classes
        _, dd = orig(P, y, *a)
        ok = [i for i, f in enumerate(dd["image"]) if os.path.exists(f)]
        ok = sorted(sorted(ok, key=lambda i: int(dd["label"][i]))[:4] + sorted(ok, key=lambda i: int(dd["label"][i]))[-4:])
        dd = {k: [v[i] for i in ok] for k, v in dd.items()}
        return Dataset.from_dict(dd).cast_column("image", Image()), dd
    load_data.load_image = few

T = {}
info = {}


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def wrap(name):
    fn = getattr(transformers.Trainer, name)

    def w(self, *a, **k):
        sync()
        t = time.perf_counter()
        r = fn(self, *a, **k)
        sync()
        T[name] = time.perf_counter() - t
        print(f"TIMING {ds} {name} {T[name]:.1f}s", flush=True)
        if name == "train":
            info.update(steps=self.state.global_step, max_steps=self.state.max_steps, epoch=self.state.epoch,
                        best=self.state.best_metric, n_train=len(self.train_dataset), evals=sum("eval_loss" in h for h in self.state.log_history))
        return r
    setattr(transformers.Trainer, name, w)


wrap("train")
wrap("predict")
ep = {"P12": 4, "P19": 2}[ds]
sys.argv = ["run_VisionTextCLS.py"] + ("--image_model swin --text_model roberta --freeze_vision_model False --freeze_text_model False "
    f"--dataset {ds} --dataset_prefix order_differ_interpolation_-*1_**2_6*6_384*384_ --seed 1799 --save_total_limit 1 "
    f"--train_batch_size {2 if smoke else 48} --eval_batch_size {2 if smoke else 128} --logging_steps 20 --save_steps 100 --epochs {ep} --learning_rate 2e-5 "
    "--n_runs 1 --n_splits 1 --do_train").split()
res = runpy.run_path("run_VisionTextCLS.py", run_name="__main__")
row = dict(timestamp=datetime.now(timezone.utc).isoformat(timespec="seconds"), method="ViTST", dataset=ds, split=1,
           epochs_run=round(info["epoch"], 2), epochs_full=ep, train_epoch_s="", val_epoch_s="", test_s=round(T["predict"], 1),
           train_total_s=round(T["train"], 1), estimated="no: full run" if info["steps"] == info["max_steps"] else "no: stopped early",
           prep_s=os.environ.get("IMG_S", ""), steps=f"{info['steps']}/{info['max_steps']}",
           auroc=info["best"], gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu", host=socket.gethostname(),
           notes=f"upsampled train {info['n_train']}, batch 48 x 4 accumulation, {info['evals']} evaluations inside training; "
                 "best model picked on test (authors' code)")
print("[ok]", row, flush=True)
if not smoke:
    head = not OUT.exists()
    with open(OUT, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        if head:
            w.writeheader()
        w.writerow(row)
