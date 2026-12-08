"""Factorial ANOVAs, contrasts and permutation checks (protocol section 10).

Per architecture x stage x metric, on the current-stage test set, with seed as a block:
  Stage 1   y ~ seed + E
  Model A   Cumulative configurations only (prior-scale design):
              Stage 2  y ~ seed + E * F * Init            Init in {GPI, PSCI}
              Stage 3  y ~ seed + E * F * S * Init        Init in {GPI, PSCI, Chained}
  Model B   Accumulation x Initialization x current scale, after averaging over the prior-stage scales
            (E for Stage 2, E and F for Stage 3) within each seed, so each Independent-GPI model enters once:
              Stage 2  y ~ seed + Acc * Init * F
              Stage 3  y ~ seed + Acc * Init * S

  NL        (new-label saving; not one of the original RQs) Each configuration that reuses prior-stage resources (Cumulative GPI/PSCI/Chained, Independent
            PSCI/Chained) with current-stage scale S or M versus the current-stage-only configuration (Independent-GPI)
            at Medium and at Large. Cell-means model y ~ seed + config fitted per (arm, baseline) on the compared cells
            only (the arm at current scale S/M plus that baseline); two-sided 95% CIs.
            Stage 2: 18 configurations x 2 baselines, Stage 3: 90 x 2.
            Verdict: superior (two-sided p_holm < .05, positive, both metrics) / match (non-inferior: H0 delta <= -1 %p,
            one-sided, Holm within the NL family, both metrics) / inferior (significantly lower, both metrics) /
            inconclusive.

Holm families follow the ORIGINAL research questions of the manuscript (decided 2026-12-08, variant A),
per architecture x metric x stage:
  RQ1  current-stage scale: all current-scale contrasts (Stage 1 E scale; Model A and Model B current scale)
  RQ2  prior-stage data accumulation: Cumulative vs Independent (Model B: Acc | Init[, current scale]) and
       prior-stage scale differences (Model A, overall and | Init)
  RQ3  initialization strategy: PSCI vs GPI and Chained vs PSCI within Independent (Model B[, | current scale]) and
       within Cumulative (Cumulative-only Model A[, | current scale]; so that Independent cells do not enter the
       error term)
  RQ4  interactions: reported as Model A / Model B ANOVA terms (Acc x Init, Acc x current scale, Init x current
       scale, ...); no separate contrast family
  NL   as above (separate family)
From 2026-12-07 to 2026-12-08 the families followed a revised RQ set (backup: out/_prev_contrasts_20261208/).
p_holm is the RQ-family adjustment; p_holm_subfamily keeps the per-family adjustment for reference.
Chained vs GPI is not tested (it is the sum of the two tested steps).

Verdicts (co-primary metrics mAP50 and mAP50-95 of the same metric set, one architecture):
  negligible    both unadjusted 95% CIs inside +-1 %p and p_holm < .05 in at least one metric
                (a real but practically negligible difference)
  equivalent    both unadjusted 95% CIs inside +-1 %p and p_holm >= .05 in both metrics
  sig+ / sig-   otherwise, p_holm < .05 in both metrics, same sign
  inconclusive  anything else
Cross-architecture verdicts (finding / architecture-specific / practically equivalent / negligible / inconclusive) are built in
make_results_tables.py.

ANOVA: OLS with sum-to-zero coding (balanced design -> type II = type III), partial eta^2, and a Freedman-Lane
permutation p-value per term (residuals of the model without that term permuted within seed blocks) as the
distribution-free robustness check. Contrasts: differences of equally weighted cell means (emmeans-style) with
t-based 95% CIs from the model's residual MSE, Holm-adjusted within each family.

Only seeds with every configuration of the stage finished are used (balanced design); the seeds used are reported.

Outputs (analysis/out/<arch>/): anova.csv, contrasts.csv, cell_means.csv, config_summary.csv, report.md
Usage: python reexp/analysis/stats.py [--arch yolo11] [--perm 5000]
"""

import os
os.environ.setdefault("OMP_NUM_THREADS", "4")  # leave CPU for the training workers
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

OUT = Path(__file__).resolve().parent / "out"
# primary: 13 classes, each test set scored only on classes with >= 10 instances in it (collect.MIN_EVAL)
# robustness check (R1-#11): classes shared by all stages. Co-primary metrics: mAP50 and mAP50-95.
PRIMARY = ["cur_eval_mAP50", "cur_eval_mAP50-95"]
SUPPLEMENTARY = ["cur_shared_mAP50", "cur_shared_mAP50-95"]
LEVELS = {"E": ["S", "M", "L"], "F": ["S", "M", "L"], "S": ["S", "M", "L"], "Acc": ["ind", "cum"],
          "Init2": ["gpi", "psci"], "Init3": ["gpi", "psci", "chained"]}
LABEL = {"ind": "Independent", "cum": "Cumulative", "gpi": "GPI", "psci": "PSCI", "chained": "Chained"}


# ----------------------------------------------------------------------------------------------------------- ANOVA
def sum_code(x, levels):
    """Sum-to-zero coding: k-1 columns, last level coded -1."""
    k = len(levels)
    m = np.zeros((len(x), k - 1))
    for i, v in enumerate(x):
        j = levels.index(v)
        if j < k - 1:
            m[i, j] = 1
        else:
            m[i, :] = -1
    return m


def design(df, factors, levels, block="seed"):
    """Columns per term: intercept, block, then every non-empty subset of `factors` (full factorial)."""
    n = len(df)
    main = {f: sum_code(df[f].tolist(), levels[f]) for f in factors}
    terms = {"Intercept": np.ones((n, 1)), block: sum_code(df[block].tolist(), sorted(df[block].unique()))}
    for r in range(1, len(factors) + 1):
        for combo in itertools.combinations(factors, r):
            cols = [np.prod(c, axis=0) for c in itertools.product(*[main[f].T for f in combo])]
            terms[":".join(combo)] = np.column_stack(cols)
    return terms


def resid_maker(X):
    q, _ = np.linalg.qr(X)
    return np.eye(len(X)) - q @ q.T


def anova(df, y, factors, levels, n_perm=5000, rng=None, block="seed"):
    terms = design(df, factors, levels, block)
    Y = df[y].to_numpy(float)
    X = np.column_stack(list(terms.values()))
    assert np.linalg.matrix_rank(X) == X.shape[1], "design not full rank"
    M_full = resid_maker(X)
    rss = Y @ M_full @ Y
    df_e = len(Y) - X.shape[1]
    assert df_e > 0, "no residual degrees of freedom"
    mse = rss / df_e
    groups = [np.flatnonzero(df[block].to_numpy() == b) for b in sorted(df[block].unique())]
    rows = []
    for name, cols in terms.items():
        if name in ("Intercept", block):
            continue
        Xr = np.column_stack([c for k, c in terms.items() if k != name])
        M_red = resid_maker(Xr)
        ss = Y @ M_red @ Y - rss
        dft = cols.shape[1]
        F = (ss / dft) / mse
        # Freedman-Lane: permute reduced-model residuals within blocks, refit both models.
        fit_r, res_r = Y - M_red @ Y, M_red @ Y
        perm = np.empty((len(Y), n_perm))
        for b in range(n_perm):
            idx = np.arange(len(Y))
            for g in groups:
                idx[g] = rng.permutation(g)
            perm[:, b] = fit_r + res_r[idx]
        rss_f = np.einsum("ij,ij->j", perm, M_full @ perm)
        rss_r = np.einsum("ij,ij->j", perm, M_red @ perm)
        F_perm = ((rss_r - rss_f) / dft) / (rss_f / df_e)
        rows.append(dict(term=name, df=dft, SS=ss, MS=ss / dft, F=F, p=stats.f.sf(F, dft, df_e),
                         p_perm=(1 + np.sum(F_perm >= F - 1e-12)) / (n_perm + 1), partial_eta2=ss / (ss + rss)))
    out = pd.DataFrame(rows)
    out["df_resid"], out["MSE"] = df_e, mse
    return out, mse, df_e


# ------------------------------------------------------------------------------------------------------- contrasts
def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p) - rank) * p[i])
        adj[i] = min(running, 1.0)
    return adj


def contrast(cells, factors, a, b, mse, df_e, n_block):
    """mean of cells matching filter a  minus  mean of cells matching filter b (cells equally weighted)."""
    def pick(f):
        m = np.ones(len(cells), bool)
        for k, v in f.items():
            m &= cells[k].to_numpy() == v
        return cells[m]

    A, B = pick(a), pick(b)
    assert len(A) and len(B) and not set(A.index) & set(B.index)
    est = A["mean"].mean() - B["mean"].mean()
    se = np.sqrt(mse / n_block * (1 / len(A) + 1 / len(B)))
    t = est / se
    q = stats.t.ppf(0.975, df_e)
    return dict(estimate=est, se=se, ci_low=est - q * se, ci_high=est + q * se, t=t, df=df_e,
                p=2 * stats.t.sf(abs(t), df_e))


def describe(f):
    return ", ".join(f"{k}={LABEL.get(v, v)}" for k, v in f.items()) if f else "all"


def run_contrasts(cells, families, mse, df_e, n_block):
    rows = []
    for fam, pairs in families.items():
        res = [dict(family=fam, contrast=f"[{describe(a)}] - [{describe(b)}]",
                    **contrast(cells, None, a, b, mse, df_e, n_block)) for a, b in pairs]
        for r, ph in zip(res, holm([r["p"] for r in res])):
            r["p_holm"] = ph
        rows += res
    return rows


def pairs_within(levels_of, fixed_sets, factor):
    """All pairwise comparisons of `factor` levels (later level minus earlier) within each fixed combination."""
    out = []
    for fixed in fixed_sets:
        for x, y in itertools.combinations(levels_of, 2):
            out.append(({**fixed, factor: y}, {**fixed, factor: x}))
    return out


def inherit_pairs(stage, fixed_sets):
    """RQ2 from Model B: Independent PSCI - GPI and Independent Chained - PSCI (Stage 3).
    Cumulative Chained - PSCI comes from the Cumulative-only Model A."""
    out = []
    for fixed in fixed_sets:
        out.append(({**fixed, "Acc": "ind", "Init": "psci"}, {**fixed, "Acc": "ind", "Init": "gpi"}))
        if stage == 3:
            out.append(({**fixed, "Acc": "ind", "Init": "chained"}, {**fixed, "Acc": "ind", "Init": "psci"}))
    return out


def grid(**kw):
    keys = list(kw)
    return [dict(zip(keys, v)) for v in itertools.product(*kw.values())]


# ---------------------------------------------------------------------------------------------------------- models
def prep(cfg, stage):
    d = cfg[(cfg.stage == stage) & ~cfg.baseline].copy()
    d = d.rename(columns={"E_scale": "E", "F_scale": "F", "S_scale": "S", "accumulation": "Acc", "init": "Init"})
    return d


def complete_seeds(cfg, stage):
    return [s for s in sorted(cfg.seed.unique()) if cfg[(cfg.seed == s) & (cfg.stage == stage)]["done"].all()]


def analyses(cfg):
    """Yield (stage, model, data, factors, levels, contrast families)."""
    # Stage 1
    seeds = complete_seeds(cfg, 1)
    if len(seeds) >= 2:
        d = prep(cfg, 1)
        d = d[d.seed.isin(seeds)]
        fam = {"E scale (Stage 1)": pairs_within(LEVELS["E"], [{}], "E")}
        yield 1, "Stage1", d, ["E"], LEVELS, fam, seeds

    for stage, cur, prior in ((2, "F", ["E"]), (3, "S", ["E", "F"])):
        seeds = complete_seeds(cfg, stage)
        if len(seeds) < 2:
            continue
        d = prep(cfg, stage)
        d = d[d.seed.isin(seeds)]
        inits = LEVELS["Init2"] if stage == 2 else LEVELS["Init3"]
        lv = {**LEVELS, "Init": inits}

        # Model A: Cumulative only, prior scales x current scale x Init
        a = d[d.Acc == "cum"]
        fa = prior + [cur, "Init"]
        # RQ3: PSCI vs GPI within Cumulative, from this Cumulative-only model (decided 2026-12-07)
        famA = {
            "A: Init | Cumulative (PSCI-GPI)": [({"Init": "psci"}, {"Init": "gpi"})],
            f"A: Init | Cumulative, {cur} (PSCI-GPI)": [({"Init": "psci", cur: s}, {"Init": "gpi", cur: s}) for s in LEVELS[cur]],
        }
        if stage == 3:  # RQ2: Chained vs PSCI within Cumulative, same Cumulative-only model (decided 2026-12-07)
            famA["A: Init | Cumulative (Chained-PSCI)"] = [({"Init": "chained"}, {"Init": "psci"})]
            famA[f"A: Init | Cumulative, {cur} (Chained-PSCI)"] = [({"Init": "chained", cur: s}, {"Init": "psci", cur: s})
                                                                  for s in LEVELS[cur]]
        for p in prior + [cur]:
            famA[f"A: {p} scale (Cumulative)"] = pairs_within(LEVELS[p], [{}], p)
            famA[f"A: {p} scale | Init (Cumulative)"] = pairs_within(LEVELS[p], grid(Init=inits), p)
        yield stage, "A", a, fa, lv, famA, seeds

        # Model B: average over the prior scales within seed x Acc x Init x current scale
        b = d.groupby(["seed", "Acc", "Init", cur], as_index=False)[PRIMARY + SUPPLEMENTARY].mean()
        inh = "Ind PSCI-GPI" + (", Ind Chained-PSCI" if stage == 3 else "")
        famB = {
            "B: Acc | Init": [({"Acc": "cum", "Init": i}, {"Acc": "ind", "Init": i}) for i in inits],
            f"B: Init | Acc ({inh})": inherit_pairs(stage, [{}]),
            f"B: Acc | Init, {cur}": [({"Acc": "cum", "Init": i, cur: s}, {"Acc": "ind", "Init": i, cur: s})
                                      for i in inits for s in LEVELS[cur]],
            f"B: Init | Acc, {cur} ({inh})": inherit_pairs(stage, grid(**{cur: LEVELS[cur]})),
            f"B: {cur} scale | Acc, Init": pairs_within(LEVELS[cur], grid(Acc=LEVELS["Acc"], Init=inits), cur),
        }
        yield stage, "B", b, ["Acc", "Init", cur], lv, famB, seeds


# ---------------------------------------------------------------------------------------------------- RQ families
RQ_ORDER = ["RQ1", "RQ2", "RQ3", "NL"]


def rq_of(stage, family):
    """Original manuscript RQs (variant A): current-scale contrasts at each Init/Acc stay with their main effect."""
    cur = {1: "E", 2: "F", 3: "S"}[stage]
    if family.startswith("NL"):
        return "NL"
    if stage == 1 or family.startswith((f"A: {cur} scale", f"B: {cur} scale")):
        return "RQ1"  # current-stage scale
    if family.startswith(("B: Acc", "A: E scale", "A: F scale")):
        return "RQ2"  # accumulation: Cum vs Ind, prior-stage scales
    if family.startswith(("B: Init", "A: Init")):
        return "RQ3"  # initialization
    raise ValueError(f"unmapped family: stage {stage}, {family}")


def rq4_contrasts(cfg, stage, seeds, metrics):
    """Each configuration reusing prior-stage resources with current scale S or M versus current-only (Ind-GPI) M and L."""
    cur, prior = ("F", ["E"]) if stage == 2 else ("S", ["E", "F"])
    d = cfg[(cfg.stage == stage) & cfg.seed.isin(seeds)].rename(
        columns={"E_scale": "E", "F_scale": "F", "S_scale": "S", "accumulation": "Acc", "init": "Init"})
    inits = ["gpi", "psci"] + (["chained"] if stage == 3 else [])
    arms = [("cum", i) for i in inits] + [("ind", i) for i in inits if i != "gpi"]
    d = d.copy()
    for k in ("E", "F", "S"):
        if k in d:
            d[k] = d[k].fillna("-")
    d["key"] = d.E + d.F + d.S + "|" + d.Acc + "-" + d.Init
    rows = []
    for bsc in ("L", "M"):
        bf = {"Acc": "ind", "Init": "gpi", cur: bsc}
        base = d[d.baseline & (d[cur] == bsc)]
        bkey = base.key.iloc[0]
        for acc, i in arms:
            # fitted on the compared cells only (this arm at current scale S/M + this baseline), as in extra_tests T4/T5,
            # so unstable cells of other arms or baselines do not inflate the pooled variance
            data = pd.concat([d[~d.baseline & (d.Acc == acc) & (d.Init == i) & d[cur].isin(["S", "M"])], base])
            for y in metrics:
                Y = data.pivot(index="key", columns="seed", values=y)
                assert not Y.isna().any().any() and Y.shape[1] == len(seeds), "NL unbalanced"
                M = Y.to_numpy(float)
                k, n = M.shape
                r = M - M.mean(1, keepdims=True) - M.mean(0, keepdims=True) + M.mean()
                df_e = (k - 1) * (n - 1)
                mse = (r ** 2).sum() / df_e
                q = stats.t.ppf(0.975, df_e)
                se = np.sqrt(2 * mse / n)
                for sc in ("S", "M"):
                    for pv in itertools.product(LEVELS["E"], repeat=len(prior)):
                        f = {"Acc": acc, "Init": i, **dict(zip(prior, pv)), cur: sc}
                        key = "".join(f.get(c, "-") for c in ("E", "F", "S")) + f"|{acc}-{i}"
                        est = Y.loc[key].mean() - Y.loc[bkey].mean()
                        t = est / se
                        rows.append(dict(stage=stage, model="NL", metric=y, n_seeds=n,
                                         family=f"NL: reuse (current scale S/M) vs current-only {bsc}",
                                         contrast=f"[{describe(f)}] - [{describe(bf)}]", estimate=est, se=se,
                                         ci_low=est - q * se, ci_high=est + q * se, t=t, df=df_e,
                                         p=2 * stats.t.sf(abs(t), df_e), baseline=bsc, arm=f"{acc}-{i}",
                                         lower95_1s=est - stats.t.ppf(0.95, df_e) * se,
                                         p_ni=stats.t.sf((est + NI_MARGIN) / se, df_e),
                                         cur_scale=sc, prior="-".join(pv)))
    return rows


def rq_holm(ct):
    ct = ct.rename(columns={"p_holm": "p_holm_subfamily"})
    ct["rq"] = [rq_of(s, f) for s, f in zip(ct.stage, ct.family)]
    ct["p_holm"] = ct.groupby(["stage", "metric", "rq"])["p"].transform(lambda p: pd.Series(holm(p.to_numpy()), index=p.index))
    r4 = ct.rq == "NL"
    ct.loc[r4, "p_ni_holm"] = ct[r4].groupby(["stage", "metric"])["p_ni"].transform(
        lambda p: pd.Series(holm(p.to_numpy()), index=p.index))
    return ct


MARGIN = 0.01  # +-1 %p for "equivalent"/"negligible" and NL "match" (decided 2026-12-07)


NI_MARGIN = 0.01  # NL "match" = non-inferior by 1 %p (one-sided, Holm within the NL family; decided 2026-12-07)


def rq4_verdict(r50, r95):
    """NL (new labels): superior (two-sided sig +, both metrics) / match (non-inferior at -1 %p in both metrics) / inferior / ?"""
    rr = (r50, r95)
    if all(r.p_holm < 0.05 and r.estimate > 0 for r in rr):
        return "sig+"
    if all(r.p_ni_holm < 0.05 for r in rr):
        return "ni"
    if all(r.p_holm < 0.05 and r.estimate < 0 for r in rr):
        return "sig-"
    return "inconclusive"


def arch_verdict(r50, r95):
    """Verdict for one architecture from the two co-primary metric rows (estimate, ci_low, ci_high, p_holm)."""
    rr = (r50, r95)
    if all(r.ci_low > -MARGIN and r.ci_high < MARGIN for r in rr):
        return "negligible" if any(r.p_holm < 0.05 for r in rr) else "equivalent"
    if all(r.p_holm < 0.05 for r in rr) and np.sign(r50.estimate) == np.sign(r95.estimate):
        return "sig+" if r50.estimate > 0 else "sig-"
    return "inconclusive"


def add_verdicts(ct):
    """Per-architecture verdict from the two co-primary metrics of the same set (eval or shared)."""
    ct = ct.copy()
    ct["set"] = ct.metric.str.extract(r"cur_(eval|shared)_")[0]
    ct["ci_within_margin"] = (ct.ci_low > -MARGIN) & (ct.ci_high < MARGIN)
    keys = ["stage", "model", "family", "contrast", "set"]
    verdict = {}
    for k, g in ct.groupby(keys):
        assert len(g) == 2, k
        g = g.sort_values("metric")  # mAP50 before mAP50-95
        verdict[k] = rq4_verdict(g.iloc[0], g.iloc[1]) if k[1] == "NL" else arch_verdict(g.iloc[0], g.iloc[1])
    ct["verdict_arch"] = [verdict[tuple(r)] for r in ct[keys].itertuples(index=False)]
    return ct


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", nargs="+", default=["yolo11", "rtdetr"])
    ap.add_argument("--perm", type=int, default=5000)
    a = ap.parse_args()
    for arch in a.arch:
        d = OUT / arch
        if not (d / "configs.csv").exists():
            print(f"{arch}: run collect.py first")
            continue
        cfg = pd.read_csv(d / "configs.csv", keep_default_na=False, na_values=[""])
        cfg["baseline"] = cfg["baseline"].astype(str) == "True"
        cfg["done"] = cfg["done"].astype(str) == "True"
        rng = np.random.default_rng(0)
        an_rows, ct_rows, cm_rows, used = [], [], [], {}
        for stage, model, data, factors, lv, fams, seeds in analyses(cfg):
            used[f"stage{stage}"] = seeds
            n_block = len(seeds)
            sizes = data.groupby(factors).size()
            assert (sizes == n_block).all() and len(sizes) == np.prod([len(lv[f]) for f in factors]), "unbalanced"
            for y in PRIMARY + SUPPLEMENTARY:
                tab, mse, df_e = anova(data, y, factors, lv, a.perm, rng)
                tab.insert(0, "metric", y)
                tab.insert(0, "model", model)
                tab.insert(0, "stage", stage)
                an_rows.append(tab)
                cells = data.groupby(factors)[y].agg(["mean", "std"]).reset_index()
                for r in cells.itertuples():
                    cm_rows.append(dict(stage=stage, model=model, metric=y, n_seeds=n_block, mean=r.mean, sd=r.std,
                                        **{f: getattr(r, f) for f in factors}))
                for r in run_contrasts(cells, fams, mse, df_e, n_block):
                    ct_rows.append(dict(stage=stage, model=model, metric=y, n_seeds=n_block, **r))
        if not an_rows:
            print(f"{arch}: not enough complete seeds")
            continue
        for stage in (2, 3):
            if f"stage{stage}" in used:
                ct_rows += rq4_contrasts(cfg, stage, used[f"stage{stage}"], PRIMARY + SUPPLEMENTARY)
        anova_df = pd.concat(an_rows, ignore_index=True)
        ct = add_verdicts(rq_holm(pd.DataFrame(ct_rows)))
        cm = pd.DataFrame(cm_rows)
        anova_df.to_csv(d / "anova.csv", index=False)
        ct.to_csv(d / "contrasts.csv", index=False)
        cm.to_csv(d / "cell_means.csv", index=False)

        # Per-configuration mean +- SD over seeds (all 207 configurations, all metrics on all test sets).
        mcols = [c for c in cfg.columns if "mAP" in c]
        keys = ["stage", "E_scale", "F_scale", "S_scale", "accumulation", "init", "baseline", "unique_or_reused"]
        done = cfg[cfg.done]
        summ = done.groupby(keys, dropna=False)[mcols].agg(["mean", "std"])
        summ.columns = [f"{m}_{s}" for m, s in summ.columns]
        summ.insert(0, "n_seeds", done.groupby(keys, dropna=False).size())
        summ.reset_index().to_csv(d / "config_summary.csv", index=False)

        write_report(d, arch, anova_df, ct, used)
        print(f"{arch}: seeds used {used} -> {d}")


def fmt_p(p):
    return "<.001" if p < 0.001 else f"{p:.3f}"


def write_report(d, arch, an, ct, used):
    shared = json.loads((d / "shared_classes.json").read_text()) if (d / "shared_classes.json").exists() else {}
    L = [f"# {arch}: ANOVA and contrasts (current-stage test set)", "",
         f"- Seeds used per stage: {used}",
         f"- Primary (eval_*): classes with >= {shared.get('eval_min_instances')} instances in the test set: "
         f"{shared.get('eval_classes')}",
         f"- Robustness check (shared_*, set {shared.get('set')}): {shared.get('classes')}",
         "- p: F-test; p_perm: Freedman-Lane permutation within seed blocks; contrasts Holm-adjusted per research-question family (original RQ1 current scale, RQ2 accumulation, RQ3 initialization; NL new labels) within stage and metric; 95% CIs unadjusted; verdict from both co-primary metrics (negligible/equivalent = both CIs inside +-1 %p with/without a significant metric; else sig+/sig-/inconclusive).", ""]
    for metric in PRIMARY + SUPPLEMENTARY:
        L += [f"## {metric}" + (" (primary)" if metric in PRIMARY else " (robustness check)"), ""]
        for (stage, model), g in an[an.metric == metric].groupby(["stage", "model"], sort=False):
            L += [f"### Stage {stage}, model {model} (df_resid={g.df_resid.iloc[0]})", "",
                  "| term | df | F | p | p_perm | partial η² |", "|---|---|---|---|---|---|"]
            L += [f"| {r.term} | {r.df} | {r.F:.2f} | {fmt_p(r.p)} | {fmt_p(r.p_perm)} | {r.partial_eta2:.3f} |"
                  for r in g.itertuples()]
            c = ct[(ct.metric == metric) & (ct.stage == stage) & (ct.model == model)]
            # report.md shows the families not conditioned on the current scale; contrasts.csv has all of them
            main_fams = [f for f in c.family.unique() if not any(s in f for s in ("| F", "| S", ", F", ", S"))]
            for fam in main_fams:
                L += ["", f"**{fam}** ({c[c.family == fam].rq.iloc[0]})", "", "| contrast | Δ | 95% CI | p_holm | verdict |", "|---|---|---|---|---|"]
                L += [f"| {r.contrast} | {r.estimate:+.4f} | [{r.ci_low:+.4f}, {r.ci_high:+.4f}] | {fmt_p(r.p_holm)} | {r.verdict_arch} |"
                      for r in c[c.family == fam].itertuples()]
            L.append("")
        for stage in (2, 3):
            c = ct[(ct.metric == metric) & (ct.stage == stage) & (ct.model == "NL")]
            if len(c):
                L += [f"### Stage {stage}, NL new labels (cell-means model, df_resid={c.df.iloc[0]}; sig+ superior, ni = match (non-inferior at -1 %p), sig- inferior)", "",
                      "| contrast | Δ | 95% CI | p_holm | verdict |", "|---|---|---|---|---|"]
                L += [f"| {r.contrast} | {r.estimate:+.4f} | [{r.ci_low:+.4f}, {r.ci_high:+.4f}] | {fmt_p(r.p_holm)} | {r.verdict_arch} |"
                      for r in c.itertuples()]
                L.append("")
    (d / "report.md").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
