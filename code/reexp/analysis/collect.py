"""Collect per-run results into analysis tables (protocol sections 6-8).

Outputs (analysis/out/<arch>/):
  runs.csv       one row per unique training run (171 per seed): metadata and mAP on the three stage test sets, and
                 cur_* = the metric on the run's own (current-stage) test set. Three class sets:
                   eval_*    primary: AP averaged over the 13 classes, keeping only classes with >= MIN_EVAL instances
                             in that test set (E 13 classes, F 8, S 9)
                   shared_*  robustness check (R1-#11): the classes shared by all stages (shared_classes())
                   (no prefix) Ultralytics mAP over every class present in the test set, kept for reference only
  configs.csv    one row per paper configuration (207 per seed), joined to the run that provides its model;
                 unique_or_reused marks the Independent-GPI configurations that reuse a run
  perclass.csv   long table of per-class AP for every run x test stage

Usage: python reexp/analysis/collect.py [--arch yolo11 rtdetr]
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import NAMES, RESULTS_DIR, STAGES, pool_dir, test_dir  # noqa: E402
from plan import configs_for, runs_for  # noqa: E402

OUT = Path(__file__).resolve().parent / "out"
SEEDS = [0, 1, 2]
MIN_POOL, MIN_TEST = 100, 20  # shared-class criterion (protocol section 6)
MIN_EVAL = 10  # primary metric: a class is scored on a test set only with >= 10 instances there (protocol section 6)
# The protocol text listed 8 classes, but the criterion applied to the built data gives 6: Pump truck has 88 instances
# in the E pool and Concrete mixer 92 in the S pool / 17 in the S test set. "protocol8" reproduces the 8-class list.
SHARED_SETS = {"protocol8": ["Worker", "Static crane", "Hanging head", "Excavator", "Truck", "Pump truck",
                             "Concrete mixer", "Other vehicle"]}


def class_counts(d: Path):
    n = [0] * len(NAMES)
    for f in (d / "labels").iterdir():
        for line in f.read_text().splitlines():
            if line.strip():
                n[int(line.split()[0])] += 1
    return n


def shared_classes(which="rule"):
    """'rule': classes with >= MIN_POOL instances in every stage training pool and >= MIN_TEST in every stage test set.
    Otherwise a named list from SHARED_SETS."""
    if which != "rule":
        return [NAMES.index(n) for n in SHARED_SETS[which]]
    pools = [class_counts(pool_dir(st)) for st in STAGES]
    tests = [class_counts(test_dir(st)) for st in STAGES]
    return [c for c in range(len(NAMES)) if min(p[c] for p in pools) >= MIN_POOL and min(t[c] for t in tests) >= MIN_TEST]


def eval_classes():
    """Per test stage (1..3): classes with >= MIN_EVAL instances in that stage's test set."""
    return {k: [c for c, n in enumerate(class_counts(test_dir(st))) if n >= MIN_EVAL] for k, st in enumerate(STAGES, 1)}


def collect(arch, shared):
    ev = eval_classes()
    res = RESULTS_DIR / arch
    runs, per_class = [], []
    for seed in SEEDS:
        for r in runs_for(arch, seed):
            js = res / f"{r.run_id}.json"
            if not js.exists():
                continue
            row = json.loads(js.read_text())
            pc = list(csv.DictReader(open(res / f"{r.run_id}_perclass.csv")))
            per_class += pc
            for k in (1, 2, 3):
                ap = {int(x["class_id"]): x for x in pc if int(x["test_stage"]) == k}
                missing = [NAMES[c] for c in set(shared) | set(ev[k]) if c not in ap]
                assert not missing, f"{r.run_id} S{k}: classes missing from evaluation {missing}"
                row[f"eval_mAP50_S{k}"] = sum(float(ap[c]["AP50"]) for c in ev[k]) / len(ev[k])
                row[f"eval_mAP50-95_S{k}"] = sum(float(ap[c]["AP50_95"]) for c in ev[k]) / len(ev[k])
                row[f"shared_mAP50_S{k}"] = sum(float(ap[c]["AP50"]) for c in shared) / len(shared)
                row[f"shared_mAP50-95_S{k}"] = sum(float(ap[c]["AP50_95"]) for c in shared) / len(shared)
            for m in ("eval_mAP50", "eval_mAP50-95", "shared_mAP50", "shared_mAP50-95", "mAP50", "mAP50-95"):
                row[f"cur_{m}"] = row[f"{m}_S{r.stage}"]
            runs.append(row)
    if not runs:
        return None
    runs = pd.DataFrame(runs)
    meta = ["run_id", "arch", "seed", "stage", "E_scale", "F_scale", "S_scale", "accumulation", "init", "source_run_id"]
    metrics = [f"{p}{m}_S{k}" for p in ("eval_", "shared_", "") for m in ("mAP50", "mAP50-95") for k in (1, 2, 3)]
    cur = [f"cur_{p}{m}" for p in ("eval_", "shared_", "") for m in ("mAP50", "mAP50-95")]
    rest = [c for c in runs.columns if c not in meta + metrics + cur]
    runs = runs[meta + cur + metrics + rest]

    cfg = pd.DataFrame([c for s in SEEDS for c in configs_for(arch, s)])
    cfg["unique_or_reused"] = ["reused" if (c.accumulation == "ind" and c.init == "gpi" and c.stage > 1 and not c.baseline)
                               else "unique" for c in cfg.itertuples()]
    keep = ["run_id", "source_run_id", "n_train_images", "n_train_instances", "total_iterations"] + cur + metrics
    cfg = cfg.merge(runs[keep], on="run_id", how="left")
    cfg["done"] = cfg["cur_eval_mAP50"].notna()
    return runs, cfg, pd.DataFrame(per_class)


def completeness(cfg):
    """Seeds whose configurations are all done, per stage (the ANOVAs need a balanced design)."""
    out = {}
    for st in (1, 2, 3):
        out[st] = [s for s in SEEDS if cfg[(cfg.seed == s) & (cfg.stage == st)]["done"].all()]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", nargs="+", default=["yolo11", "rtdetr"])
    ap.add_argument("--shared-set", default="rule", choices=["rule", *SHARED_SETS])
    a = ap.parse_args()
    shared = shared_classes(a.shared_set)
    print(f"shared classes ({a.shared_set}):", [NAMES[c] for c in shared])
    ev = eval_classes()
    print(f"evaluated classes per test set (>= {MIN_EVAL} instances):", {k: len(v) for k, v in ev.items()})
    for arch in a.arch:
        got = collect(arch, shared)
        if got is None:
            print(f"{arch}: no results yet")
            continue
        runs, cfg, pc = got
        d = OUT / (arch if a.shared_set == "rule" else f"{arch}_{a.shared_set}")  # sensitivity sets go elsewhere
        d.mkdir(parents=True, exist_ok=True)
        (d / "shared_classes.json").write_text(json.dumps(dict(
            set=a.shared_set, classes=[NAMES[c] for c in shared],
            eval_min_instances=MIN_EVAL, eval_classes={k: [NAMES[c] for c in v] for k, v in ev.items()})))
        runs.to_csv(d / "runs.csv", index=False)
        cfg.to_csv(d / "configs.csv", index=False)
        pc.to_csv(d / "perclass.csv", index=False)
        print(f"{arch}: {len(runs)} runs done, {int(cfg.done.sum())}/{len(cfg)} configurations; "
              f"complete seeds per stage {completeness(cfg)} -> {d}")


if __name__ == "__main__":
    main()
