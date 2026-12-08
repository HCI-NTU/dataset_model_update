"""Formal tests for the results that previously had descriptive statistics only.

Model: configuration-level cell-means model with seed as a block, y ~ seed + config, fitted on the set of
configurations entering each analysis (T4: Cumulative configurations + the baseline cells; T5: the compared
accumulation arm only, as in stats.py Model A; T2: all configurations of the stage), so collapsed cells that are not
compared do not inflate the pooled variance (balanced: every configuration has every seed). Contrasts are differences of
equally weighted cell means with SE = sqrt(MSE/n_seed * (1/|A| + 1/|B|)), the same machinery as stats.py.
Robustness: the same contrast computed within each seed and tested with a one-sample t on the n_seed values
(df = n_seed - 1, no pooling of variance; low power with 3 seeds).

Tests (all on per-seed configuration results in out/<arch>/configs.csv):
  T1 cross-stage   Single-stage Ind-GPI models: off-stage model minus in-stage model on the same test set, same scale
                   (one model per test stage x scale, df = 4). Two-sided, Holm per (test stage).
  T2 forgetting    Stage 2/3 models on earlier test sets: Cum minus Ind for each Init at each current scale
                   (equal-weight average over prior scales). Two-sided, Holm per (stage, test set).
  T3 specialist    Stage 2/3 Cumulative models (averaged over the other scales) minus the single-stage specialist
                   of the same scale on that specialist's test set. Two-sided, Holm per (stage, test set).
  T4 non-inferior  Finding 5: Cumulative with fewer NEW current-stage labels (S or M current scale) plus history
                   versus 4,000 new labels without history: (a) Ind-GPI L, (b) Ind-PSCI L with the same prior scales.
                   H0: delta <= -margin, one-sided; margins 1 and 2 %p. Holm per (stage, baseline, margin).
                   Two-sided superiority p (Holm per stage, baseline) is reported as well.
  T5 equivalence   "No difference" findings: Cum PSCI-GPI per current scale, Chained-PSCI (Cum and Ind)
                   per current scale and overall. Judged in make_results_tables.py (2026-12-07): equivalent = p_holm >= .05
                   in both metrics and the unadjusted 95% CI inside +-2 %p. TOST p (90% CI, margins 1 and 2 %p, Holm per
                   (stage, family, margin)) kept for reference.
Margins were chosen after seeing the results (state this in the paper). The same absolute margin is used for
mAP50 and mAP50-95.

Outputs: out/<arch>/extra_tests.csv
Usage: python reexp/analysis/extra_tests.py [--arch yolo11 rtdetr]
"""
import argparse
import itertools
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from stats import holm

OUT = Path(__file__).resolve().parent / "out"
METRICS = ["eval_mAP50", "eval_mAP50-95", "shared_mAP50", "shared_mAP50-95"]
SC = ["S", "M", "L"]
MARGINS = [0.01, 0.02]
NAME = {"S1": "E", "S2": "F", "S3": "S"}


def load(arch):
    c = pd.read_csv(OUT / arch / "configs.csv", keep_default_na=False, na_values=[""])
    c = c[c.unique_or_reused == "unique"].rename(columns={"E_scale": "E", "F_scale": "F", "S_scale": "S",
                                                          "accumulation": "Acc", "init": "Init"})
    for k in ("E", "F", "S"):
        c[k] = c[k].fillna("-")
    c["key"] = c.stage.astype(str) + "|" + c.E + c.F + c.S + "|" + c.Acc + "-" + c.Init
    return c


class CellModel:
    """y ~ seed + config on the rows given; per-seed matrix kept for the seed-level robustness test."""

    def __init__(self, rows, ycol):
        self.cells = rows.drop_duplicates("key").set_index("key")[["stage", "E", "F", "S", "Acc", "Init"]]
        self.Y = rows.pivot(index="key", columns="seed", values=ycol).loc[self.cells.index]
        assert not self.Y.isna().any().any(), "unbalanced"
        Y = self.Y.to_numpy(float)
        k, n = Y.shape
        r = Y - Y.mean(1, keepdims=True) - Y.mean(0, keepdims=True) + Y.mean()
        self.df = (k - 1) * (n - 1)
        self.mse = (r ** 2).sum() / self.df
        self.n = n

    def pick(self, f):
        m = np.ones(len(self.cells), bool)
        for k, v in f.items():
            m &= (self.cells[k] == v).to_numpy()
        assert m.any(), f
        return m

    def contrast(self, a, b):
        A, B = self.pick(a), self.pick(b)
        assert not (A & B).any()
        Y = self.Y.to_numpy(float)
        per_seed = Y[A].mean(0) - Y[B].mean(0)
        est = per_seed.mean()
        se = np.sqrt(self.mse / self.n * (1 / A.sum() + 1 / B.sum()))
        se_seed = per_seed.std(ddof=1) / np.sqrt(self.n)
        return est, se, se_seed


def two_sided(est, se, df):
    return 2 * stats.t.sf(abs(est / se), df)


def row(test, stage, test_set, family, label, metric, est, se, se_seed, df, n, **kw):
    q = stats.t.ppf(0.975, df)
    return dict(test=test, stage=stage, test_set=test_set, family=family, contrast=label, metric=metric,
                estimate=est, se=se, ci_low=est - q * se, ci_high=est + q * se, df=df,
                p=two_sided(est, se, df), p_seed=two_sided(est, se_seed, n - 1), **kw)


def single_stage(cfg):
    """Ind-GPI specialists: stage 1 E-x, stage 2 baseline F-x, stage 3 baseline S-x, tagged by train stage+scale."""
    s1 = cfg[cfg.stage == 1].assign(train="E", scale=lambda d: d.E)
    s2 = cfg[(cfg.stage == 2) & (cfg.E == "-") & (cfg.Acc == "ind") & (cfg.Init == "gpi")].assign(train="F", scale=lambda d: d.F)
    s3 = cfg[(cfg.stage == 3) & (cfg.E == "-") & (cfg.F == "-") & (cfg.Acc == "ind") & (cfg.Init == "gpi")].assign(train="S", scale=lambda d: d.S)
    out = pd.concat([s1, s2, s3])
    assert len(out.key.unique()) == 9
    return out


def t1_cross(cfg, metric):
    rows = []
    sp = single_stage(cfg)
    for t in ("S1", "S2", "S3"):
        fam = []
        for sc in SC:  # one model per scale: the collapsed RT-DETR S-scale models do not inflate the M/L variance
            spc = sp[sp.scale == sc]
            m = CellModel(spc, f"{metric}_{t}")
            m.cells["train"], m.cells["scale"] = spc.drop_duplicates("key").set_index("key").loc[m.cells.index, ["train", "scale"]].T.values
            for tr in ("E", "F", "S"):
                if tr == NAME[t]:
                    continue
                e, se, ss = m.contrast({"train": tr, "scale": sc}, {"train": NAME[t], "scale": sc})
                fam.append(row("T1 cross-stage", 0, NAME[t], f"test {NAME[t]}", f"[{tr}-only {sc}] - [{NAME[t]}-only {sc}]",
                               metric, e, se, ss, m.df, m.n))
        rows += finish(fam, "p", "p_seed")
    return rows


def finish(fam, *pcols):
    for pc in pcols:
        for r, ph in zip(fam, holm([r[pc] for r in fam])):
            r[pc + "_holm"] = ph
    return fam


def stage_rows(cfg, stage):
    return cfg[cfg.stage == stage]


def t2_forgetting(cfg, metric):
    rows = []
    for stage, tests in ((2, ["S1"]), (3, ["S1", "S2"])):
        cur = "F" if stage == 2 else "S"
        inits = ["gpi", "psci"] + (["chained"] if stage == 3 else [])
        for t in tests:
            m = CellModel(stage_rows(cfg, stage), f"{metric}_{t}")
            fam = []
            for i in inits:
                for sc in SC:
                    b = {"Acc": "ind", "Init": i, cur: sc}
                    e, se, ss = m.contrast({"Acc": "cum", "Init": i, cur: sc}, b)
                    fam.append(row("T2 forgetting", stage, NAME[t], "Cum - Ind | Init, current scale",
                                   f"[Cum-{i.upper()} {cur}={sc}] - [Ind-{i.upper()} {cur}={sc}]", metric, e, se, ss, m.df, m.n))
            rows += finish(fam, "p", "p_seed")
    return rows


def t3_specialist(cfg, metric):
    rows = []
    sp = single_stage(cfg)
    for stage, tests in ((2, ["S1"]), (3, ["S1", "S2"])):
        inits = ["gpi", "psci"] + (["chained"] if stage == 3 else [])
        for t in tests:
            spec = sp[sp.train == NAME[t]]
            data = pd.concat([stage_rows(cfg, stage)[lambda d: d.Acc == "cum"], spec.drop(columns=["train", "scale"])])
            m = CellModel(data, f"{metric}_{t}")
            fam = []
            p = NAME[t]  # prior factor matching the specialist (E or F)
            for i in inits:
                for sc in SC:
                    e, se, ss = m.contrast({"stage": stage, "Acc": "cum", "Init": i, p: sc}, {"stage": spec.stage.iloc[0], p: sc})
                    fam.append(row("T3 vs specialist", stage, p, "Cum (avg other scales) - specialist",
                                   f"[Stage {stage} Cum-{i.upper()} {p}={sc}] - [{p}-only {sc}]", metric, e, se, ss, m.df, m.n))
            rows += finish(fam, "p", "p_seed")
    return rows


def ni(est, se, margin, df):
    return stats.t.sf((est + margin) / se, df)


def t4_noninferior(cfg, metric):
    rows = []
    for stage in (2, 3):
        cur, prior = ("F", ["E"]) if stage == 2 else ("S", ["E", "F"])
        t = f"S{stage}"
        inits = ["gpi", "psci"] + (["chained"] if stage == 3 else [])
        st = stage_rows(cfg, stage)
        for base in ("Ind-GPI L", "Ind-PSCI L (same prior)"):
            binit = "gpi" if base.startswith("Ind-GPI") else "psci"
            m = CellModel(st[(st.Acc == "cum") | ((st.Acc == "ind") & (st.Init == binit) & (st[cur] == "L"))], f"{metric}_{t}")
            fam = []
            for new in ("S", "M"):
                for pv in itertools.product(SC, repeat=len(prior)):
                    pf = dict(zip(prior, pv))
                    if base.startswith("Ind-GPI"):
                        b = {"Acc": "ind", "Init": "gpi", cur: "L"}
                    else:
                        b = {"Acc": "ind", "Init": "psci", cur: "L", **pf}
                    for i in inits + ["avg"]:
                        a = {"Acc": "cum", cur: new, **pf, **({} if i == "avg" else {"Init": i})}
                        e, se, ss = m.contrast(a, b)
                        lab = "Cum-" + ("avg Init" if i == "avg" else i.upper())
                        prior_s = ",".join(f"{k}-{v}" for k, v in pf.items())
                        r = row("T4 non-inferiority", stage, cur, f"vs {base}",
                                f"[{lab}, {prior_s}, new {cur}={new}] - [{base}]", metric, e, se, ss, m.df, m.n,
                                new_labels={"S": 500, "M": 2000}[new], init=i, prior=prior_s, baseline=base)
                        for mg in MARGINS:
                            r[f"p_ni{int(mg * 100)}"] = ni(e, se, mg, m.df)
                            r[f"p_seed_ni{int(mg * 100)}"] = ni(e, ss, mg, m.n - 1)
                        r["lower90"] = e - stats.t.ppf(0.95, m.df) * se
                        fam.append(r)
            rows += finish(fam, "p", "p_ni1", "p_ni2", "p_seed_ni1", "p_seed_ni2")
    return rows


def tost(est, se, margin, df):
    return max(stats.t.sf((est + margin) / se, df), stats.t.cdf((est - margin) / se, df))


def t5_equivalence(cfg, metric):
    rows = []
    for stage in (2, 3):
        cur = "F" if stage == 2 else "S"
        st = stage_rows(cfg, stage)
        fams = {"Cum PSCI - GPI": [({"Acc": "cum", "Init": "psci", cur: s}, {"Acc": "cum", "Init": "gpi", cur: s}, f"{cur}={s}") for s in SC]
                + [({"Acc": "cum", "Init": "psci"}, {"Acc": "cum", "Init": "gpi"}, "all scales")]}
        if stage == 3:
            for acc in ("cum", "ind"):
                fams[f"{acc.capitalize()} Chained - PSCI"] = (
                    [({"Acc": acc, "Init": "chained", cur: s}, {"Acc": acc, "Init": "psci", cur: s}, f"{cur}={s}") for s in SC]
                    + [({"Acc": acc, "Init": "chained"}, {"Acc": acc, "Init": "psci"}, "all scales")])
        for fam_name, items in fams.items():
            acc = "ind" if fam_name.startswith("Ind") else "cum"
            arm = st[(st.Acc == acc) & ((st.Init != "gpi") if acc == "ind" else True)]
            m = CellModel(arm, f"{metric}_S{stage}")
            fam = []
            for a, b, lab in items:
                e, se, ss = m.contrast(a, b)
                r = row("T5 equivalence", stage, cur, fam_name, f"{fam_name}, {lab}", metric, e, se, ss, m.df, m.n)
                q90 = stats.t.ppf(0.95, m.df)
                r["ci90_low"], r["ci90_high"] = e - q90 * se, e + q90 * se
                for mg in MARGINS:
                    r[f"p_tost{int(mg * 100)}"] = tost(e, se, mg, m.df)
                    r[f"p_seed_tost{int(mg * 100)}"] = tost(e, ss, mg, m.n - 1)
                fam.append(r)
            rows += finish(fam, "p", "p_tost1", "p_tost2", "p_seed_tost1", "p_seed_tost2")
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", nargs="+", default=["yolo11", "rtdetr"])
    for arch in ap.parse_args().arch:
        cfg = load(arch)
        rows = []
        for metric in METRICS:
            for fn in (t1_cross, t2_forgetting, t3_specialist, t4_noninferior, t5_equivalence):
                rows += fn(cfg, metric)
        df = pd.DataFrame(rows)
        df.insert(0, "arch", arch)
        df.to_csv(OUT / arch / "extra_tests.csv", index=False)
        print(arch, len(df), "rows ->", OUT / arch / "extra_tests.csv")


if __name__ == "__main__":
    main()
