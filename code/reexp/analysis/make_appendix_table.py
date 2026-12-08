"""Appendix Table A1: mean current-stage eval mAP50 for every configuration (compact layout).

Rows: prior-stage scales x current-stage scale; one "current-stage only" row per current scale
(Independent + Generic Initialization does not depend on prior-stage scales).
Columns: accumulation x initialization, YOLO11n and RT-DETR-L side by side.
Input: out/results_all_configs.csv. Output: out/appendix_table_A1.md and .csv.
"""
from pathlib import Path

import pandas as pd

OUT = Path(__file__).parent / "out"
ARCH = {"yolo11": "YOLO11n", "rtdetr": "RT-DETR-L"}
SCALE = ["S", "M", "L"]
ARMS = {
    2: [("cum", "gpi"), ("cum", "psci"), ("ind", "psci")],
    3: [("cum", "gpi"), ("cum", "psci"), ("cum", "chained"), ("ind", "psci"), ("ind", "chained")],
}
ARM_LABEL = {
    ("cum", "gpi"): "Cum-GPI", ("cum", "psci"): "Cum-PSCI", ("cum", "chained"): "Cum-Chained",
    ("ind", "psci"): "Ind-PSCI", ("ind", "chained"): "Ind-Chained",
}
CUR = {1: "E_scale", 2: "F_scale", 3: "S_scale"}
PRIOR = {1: [], 2: ["E_scale"], 3: ["E_scale", "F_scale"]}
COL = "cur_eval_mAP50_mean"


def fmt(x):
    return "" if pd.isna(x) else f"{x:.3f}"


def main():
    d = pd.read_csv(OUT / "results_all_configs.csv")
    rows = []
    for stage in (1, 2, 3):
        ds = d[d.stage == stage]
        cur = CUR[stage]
        for c in SCALE:
            base = ds[(ds.accumulation == "ind") & (ds.init == "gpi") & (ds[cur] == c)]
            r = {"Stage": stage, "Prior scales": "current-stage only", "Current scale": c}
            for a in ARCH:
                v = base[base.arch == a][COL]
                r[f"{ARCH[a]} | Ind-GPI"] = v.iloc[0] if len(v) else None
            rows.append(r)
            if stage == 1:
                continue
            priors = ds[PRIOR[stage]].drop_duplicates().dropna()
            priors = priors.sort_values(PRIOR[stage], key=lambda s: s.map(SCALE.index))
            for _, p in priors.iterrows():
                sel = ds[(ds[cur] == c)]
                for k in PRIOR[stage]:
                    sel = sel[sel[k] == p[k]]
                label = ", ".join(f"{k[0]}={p[k]}" for k in PRIOR[stage])
                r = {"Stage": stage, "Prior scales": label, "Current scale": c}
                for a in ARCH:
                    for acc, ini in ARMS[stage]:
                        v = sel[(sel.arch == a) & (sel.accumulation == acc) & (sel.init == ini)][COL]
                        r[f"{ARCH[a]} | {ARM_LABEL[(acc, ini)]}"] = v.iloc[0] if len(v) else None
                rows.append(r)
    t = pd.DataFrame(rows)
    arm_cols = ["Ind-GPI"] + [ARM_LABEL[x] for x in ARMS[3]]
    cols = ["Stage", "Prior scales", "Current scale"] + [f"{ARCH[a]} | {m}" for a in ARCH for m in arm_cols]
    t = t[cols]
    t.to_csv(OUT / "appendix_table_A1.csv", index=False)

    n_vals = int(t[cols[3:]].notna().sum().sum())
    lines = [
        "# Table A1. Mean current-stage mAP50 for all configurations (three seeds)",
        "",
        "Prior scales: E = Earthmoving, F = Foundation (S = 500, M = 2,000, L = 4,000 images). "
        "Ind-GPI does not depend on prior-stage scales and is listed once per current scale "
        "(\"current-stage only\"). Blank cells: arm not defined at that stage.",
        "",
        "| " + " | ".join(c.replace(" | ", "<br>") for c in cols) + " |",
        "|" + "|".join(["---"] * 3 + ["---:"] * (len(cols) - 3)) + "|",
    ]
    for _, r in t.iterrows():
        lines.append("| " + " | ".join([str(r[c]) for c in cols[:3]] + [fmt(r[c]) for c in cols[3:]]) + " |")
    lines += ["", f"<!-- rows: {len(t)}, filled cells: {n_vals} -->"]
    (OUT / "appendix_table_A1.md").write_text("\n".join(lines) + "\n")
    print(f"rows {len(t)}, columns {len(cols)}, filled cells {n_vals}")


if __name__ == "__main__":
    main()
