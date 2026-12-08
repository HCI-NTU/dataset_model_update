"""Cross-stage matrix, retention tables and figures (protocol sections 6 and 10).

1. Domain shift: single-stage models (Independent-GPI: E-x at Stage 1, F-x at Stage 2, S-x at Stage 3) evaluated on
   all three stage test sets -> 3x3 train-stage x test-stage matrix per scale, mean and SD over seeds, plus each
   off-diagonal cell relative to the diagonal (the model's own stage) of the same column (test set).
2. Retention: Stage 2 and 3 configurations evaluated on earlier stage test sets, by Accumulation x Initialization,
   averaged over prior scales within seed.
3. Figures: cross-stage heatmaps and Accumulation x Initialization interaction plots (primary metric).

Outputs (analysis/out/<arch>/): cross_stage.csv, retention.csv, fig_cross_stage_<metric>.png,
fig_acc_init_<metric>.png
Usage: python reexp/analysis/cross_stage.py [--arch yolo11]
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

OUT = Path(__file__).resolve().parent / "out"
ABBR = {1: "E", 2: "F", 3: "S"}
SCALES = ["S", "M", "L"]
METRICS = ["eval_mAP50", "eval_mAP50-95", "shared_mAP50", "shared_mAP50-95", "mAP50", "mAP50-95"]
LABEL = {"ind": "Independent", "cum": "Cumulative", "gpi": "GPI", "psci": "PSCI", "chained": "Chained"}
COLOR = {"gpi": "tab:blue", "psci": "tab:orange", "chained": "tab:green"}  # same colour per Init in every panel


def single_stage(runs):
    """Independent-GPI models trained on one stage only, with their scale in column `scale`."""
    r = runs[(runs.accumulation == "ind") & (runs.init == "gpi")].copy()
    r["scale"] = [row[f"{ABBR[row.stage]}_scale"] for _, row in r.iterrows()]
    return r


def cross_matrix(runs):
    r = single_stage(runs)
    rows = []
    for m in METRICS:
        for sc in SCALES:
            for tr in (1, 2, 3):
                g = r[(r.stage == tr) & (r.scale == sc)]
                for te in (1, 2, 3):
                    v = g[f"{m}_S{te}"]
                    rows.append(dict(metric=m, scale=sc, train_stage=ABBR[tr], test_stage=ABBR[te],
                                     n_seeds=len(v), mean=v.mean(), sd=v.std()))
    df = pd.DataFrame(rows)
    # relative to the in-stage model on the same test set (column-wise): how much a model from another stage loses
    diag = df[df.train_stage == df.test_stage].set_index(["metric", "scale", "test_stage"])["mean"]
    df["rel_to_in_stage"] = [row["mean"] / diag[(row.metric, row.scale, row.test_stage)] for _, row in df.iterrows()]
    return df


def retention(cfg):
    rows = []
    for stage, cur in ((2, "F_scale"), (3, "S_scale")):
        d = cfg[(cfg.stage == stage) & ~cfg.baseline & cfg.done]
        for m in METRICS:
            for te in range(1, stage + 1):
                col = f"{m}_S{te}"
                per_seed = d.groupby(["seed", "accumulation", "init", cur])[col].mean().reset_index()
                g = per_seed.groupby(["accumulation", "init", cur])[col]
                for (acc, init, sc), v in g:
                    rows.append(dict(stage=stage, metric=m, test_stage=ABBR[te], accumulation=acc, init=init,
                                     current_scale=sc, n_seeds=len(v), mean=v.mean(), sd=v.std()))
    return pd.DataFrame(rows)


def fig_cross(df, metric, path, arch):
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.4), constrained_layout=True)
    sub = df[df.metric == metric]
    vmin, vmax = sub["mean"].min(), sub["mean"].max()
    for ax, sc in zip(axes, SCALES):
        g = sub[sub.scale == sc].pivot(index="train_stage", columns="test_stage", values="mean").loc[["E", "F", "S"],
                                                                                                      ["E", "F", "S"]]
        im = ax.imshow(g.to_numpy(), cmap="viridis", vmin=vmin, vmax=vmax)
        for i in range(3):
            for j in range(3):
                v = g.to_numpy()[i, j]
                ax.text(j, i, f"{v:.3f}", ha="center", va="center", color="white" if v < (vmin + vmax) / 2 else "black")
        ax.set_xticks(range(3), ["E", "F", "S"])
        ax.set_yticks(range(3), ["E", "F", "S"])
        ax.set_xlabel("test stage")
        ax.set_ylabel("training stage")
        ax.set_title(f"scale {sc}")
    fig.colorbar(im, ax=axes, shrink=0.8, label=metric)
    fig.suptitle(f"{arch}: single-stage models (Independent-GPI) across stage test sets")
    fig.savefig(path, dpi=200)
    plt.close(fig)


def fig_acc_init(cm, metric, path, arch):
    """Model-B cell means (prior scales averaged) by current scale, one panel per stage."""
    sub = cm[(cm.model == "B") & (cm.metric == f"cur_{metric}")]
    if sub.empty:
        return
    stages = sorted(sub.stage.unique())
    fig, axes = plt.subplots(1, len(stages), figsize=(5 * len(stages), 3.6), constrained_layout=True, squeeze=False)
    for ax, st in zip(axes[0], stages):
        g = sub[sub.stage == st]
        cur = "F" if st == 2 else "S"
        for (acc, init), h in g.groupby(["Acc", "Init"]):
            h = h.set_index(cur).loc[SCALES]
            ax.errorbar(range(3), h["mean"], yerr=h["sd"], marker="o", capsize=3,
                        ls="-" if acc == "cum" else "--", color=COLOR[init], label=f"{LABEL[acc]}-{LABEL[init]}")
        ax.set_xticks(range(3), [f"{cur}-{s}" for s in SCALES])
        ax.set_xlabel("current-stage scale")
        ax.set_ylabel(f"current-stage {metric}")
        ax.set_title(f"Stage {st} (n seeds = {int(g.n_seeds.iloc[0])}; prior scales averaged)")
        ax.legend(fontsize=7)
    fig.suptitle(f"{arch}: Accumulation x Initialization")
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", nargs="+", default=["yolo11", "rtdetr"])
    a = ap.parse_args()
    for arch in a.arch:
        d = OUT / arch
        if not (d / "runs.csv").exists():
            print(f"{arch}: run collect.py first")
            continue
        runs = pd.read_csv(d / "runs.csv", keep_default_na=False, na_values=[""])
        cfg = pd.read_csv(d / "configs.csv", keep_default_na=False, na_values=[""])
        cfg["baseline"] = cfg["baseline"].astype(str) == "True"
        cfg["done"] = cfg["done"].astype(str) == "True"
        cs = cross_matrix(runs)
        cs.to_csv(d / "cross_stage.csv", index=False)
        retention(cfg).to_csv(d / "retention.csv", index=False)
        for m in ("eval_mAP50", "eval_mAP50-95", "shared_mAP50", "shared_mAP50-95"):
            fig_cross(cs, m, d / f"fig_cross_stage_{m}.png", arch)
        if (d / "cell_means.csv").exists():
            cm = pd.read_csv(d / "cell_means.csv", keep_default_na=False, na_values=[""])
            for m in ("eval_mAP50", "eval_mAP50-95", "shared_mAP50", "shared_mAP50-95"):
                fig_acc_init(cm, m, d / f"fig_acc_init_{m}.png", arch)
        print(f"{arch}: cross-stage seeds per cell {sorted(cs.n_seeds.unique())} -> {d}")


if __name__ == "__main__":
    main()
