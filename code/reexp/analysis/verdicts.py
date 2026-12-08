"""Cross-architecture verdict table with English labels (used for the public release).

Reads out/<arch>/contrasts.csv (written by stats.py) for YOLO11n and RT-DETR-L and writes one row per
(stage, model, rq, family, contrast, set) with both architectures' estimates, unadjusted 95% CIs, Holm-adjusted
p-values, per-architecture verdicts, and the cross-architecture verdict.

Cross-architecture verdict (research-question contrasts):
  finding (+/-)                    both architectures significant in the same direction under both metrics
  practically equivalent           both architectures 'equivalent' (95% CIs within +-1 pp, no significant metric)
  negligible                       both 'equivalent' or 'negligible', at least one 'negligible'
  architecture-specific (<arch> +/-)  only one architecture significant
  architecture-specific (opposite directions)  both significant with opposite signs
  inconclusive                     otherwise
New-label comparisons (family 'NL'): superior / matching / inferior / inconclusive per architecture;
the cross-architecture label is the common label, 'at least matching' when one is superior and the other matching,
and 'differ' otherwise.
"""
from pathlib import Path

import pandas as pd

OUT = Path(__file__).parent / "out"
ARCHS = ["yolo11", "rtdetr"]
SHORT = {"yolo11": "YOLO11n", "rtdetr": "RT-DETR-L"}
NL_LABEL = {"sig+": "superior", "ni": "matching", "sig-": "inferior", "inconclusive": "inconclusive"}


def cross_verdict(vy, vr):
    if vy == vr and vy in ("sig+", "sig-"):
        return f"finding ({vy[-1]})"
    if vy == vr == "equivalent":
        return "practically equivalent"
    if {vy, vr} <= {"equivalent", "negligible"}:
        return "negligible"
    sig = {a: v for a, v in (("yolo11", vy), ("rtdetr", vr)) if v.startswith("sig")}
    if len(sig) == 2:
        return "architecture-specific (opposite directions)"
    if sig:
        a, v = next(iter(sig.items()))
        return f"architecture-specific ({SHORT[a]} {v[-1]})"
    return "inconclusive"


def nl_verdict(vy, vr):
    ly, lr = NL_LABEL[vy], NL_LABEL[vr]
    if ly == lr:
        return ly
    if {ly, lr} == {"superior", "matching"}:
        return "at least matching"
    return "differ"


def verdict_table(out_dir=OUT, suffix=""):
    keys = ["stage", "model", "rq", "family", "contrast", "set"]
    parts = []
    for a in ARCHS:
        d = pd.read_csv(Path(out_dir) / f"{a}{suffix}" / "contrasts.csv")
        d["m"] = d.metric.str.split("_").str[-1]
        vals = ["estimate", "ci_low", "ci_high", "p_holm"] + (["lower95_1s", "p_ni_holm"] if "p_ni_holm" in d else [])
        w = d.pivot_table(index=keys, columns="m", values=vals, aggfunc="first")
        w.columns = [f"{a}_{v}_{m}" for v, m in w.columns]
        w[f"{a}_verdict"] = d.groupby(keys).verdict_arch.first()
        parts.append(w)
    v = pd.concat(parts, axis=1).reset_index()
    v["verdict"] = [nl_verdict(y, r) if rq == "NL" else cross_verdict(y, r)
                    for y, r, rq in zip(v.yolo11_verdict, v.rtdetr_verdict, v.rq)]
    for a in ARCHS:  # per-architecture labels in words for the NL family
        nl = v.rq == "NL"
        v.loc[nl, f"{a}_verdict"] = v.loc[nl, f"{a}_verdict"].map(NL_LABEL)
    return v


if __name__ == "__main__":
    t = verdict_table()
    t.to_csv(OUT / "contrast_verdicts_en.csv", index=False)
    print(t.groupby(["set", "rq"]).verdict.value_counts().to_string())
