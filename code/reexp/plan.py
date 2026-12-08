"""Unique training runs and paper configurations per (arch, seed) (protocol sections 3, 4, 8).

Run = one unique training. Configuration = one cell of the paper's design; several configurations can map to the
same run (Independent·GPI does not depend on prior-stage scales, and the current-stage-only baseline is that model).
"""

from __future__ import annotations

from dataclasses import dataclass, field

SC = ["S", "M", "L"]


@dataclass
class Run:
    run_id: str
    arch: str
    seed: int
    stage: int
    E: str | None
    F: str | None
    S: str | None
    acc: str  # "ind" | "cum"
    init: str  # "gpi" | "psci" | "chained"
    source: str | None  # source run_id (None -> COCO pretrained)
    train_parts: list = field(default_factory=list)  # [(stage_name, scale), ...] making up the training set


def rid(arch, seed, stage, E=None, F=None, S=None, acc="ind", init="gpi"):
    parts = [f"{arch}_s{seed}_st{stage}"]
    parts += [f"{k}-{v}" for k, v in (("E", E), ("F", F), ("S", S)) if v]
    return "_".join(parts + [acc, init])


def runs_for(arch: str, seed: int) -> list:
    R = []
    m1 = lambda e: rid(arch, seed, 1, E=e)
    m2 = lambda e, f, init: rid(arch, seed, 2, E=e, F=f, acc="cum", init=init)

    for e in SC:  # Stage 1
        R.append(Run(m1(e), arch, seed, 1, e, None, None, "ind", "gpi", None, [("earthmoving", e)]))

    for f in SC:  # Stage 2
        R.append(Run(rid(arch, seed, 2, F=f), arch, seed, 2, None, f, None, "ind", "gpi", None, [("foundation", f)]))
    for e in SC:
        for f in SC:
            ind, cum = [("foundation", f)], [("earthmoving", e), ("foundation", f)]
            R.append(Run(rid(arch, seed, 2, E=e, F=f, init="psci"), arch, seed, 2, e, f, None, "ind", "psci", m1(e), ind))
            R.append(Run(m2(e, f, "gpi"), arch, seed, 2, e, f, None, "cum", "gpi", None, cum))
            R.append(Run(m2(e, f, "psci"), arch, seed, 2, e, f, None, "cum", "psci", m1(e), cum))

    for s in SC:  # Stage 3
        R.append(Run(rid(arch, seed, 3, S=s), arch, seed, 3, None, None, s, "ind", "gpi", None, [("superstructure", s)]))
    for e in SC:
        for f in SC:
            for s in SC:
                ind = [("superstructure", s)]
                cum = [("earthmoving", e), ("foundation", f), ("superstructure", s)]
                for acc, parts in (("ind", ind), ("cum", cum)):
                    for init, src in (("psci", m2(e, f, "gpi")), ("chained", m2(e, f, "psci"))):
                        R.append(Run(rid(arch, seed, 3, e, f, s, acc, init), arch, seed, 3, e, f, s, acc, init, src, parts))
                R.append(Run(rid(arch, seed, 3, e, f, s, "cum", "gpi"), arch, seed, 3, e, f, s, "cum", "gpi", None, cum))
    ids = [r.run_id for r in R]
    assert len(ids) == len(set(ids)) == 171, len(ids)
    return R


def configs_for(arch: str, seed: int) -> list:
    """Paper configurations (207 per seed), each mapped to the run that provides its model."""
    C = []

    def add(stage, E, F, S, acc, init, run_id, baseline=False):
        C.append(dict(arch=arch, seed=seed, stage=stage, E_scale=E, F_scale=F, S_scale=S, accumulation=acc,
                      init=init, baseline=baseline, run_id=run_id))

    for e in SC:
        add(1, e, None, None, "ind", "gpi", rid(arch, seed, 1, E=e))
    for f in SC:
        add(2, None, f, None, "ind", "gpi", rid(arch, seed, 2, F=f), baseline=True)
    for e in SC:
        for f in SC:
            add(2, e, f, None, "ind", "gpi", rid(arch, seed, 2, F=f))
            for acc, init in (("ind", "psci"), ("cum", "gpi"), ("cum", "psci")):
                add(2, e, f, None, acc, init, rid(arch, seed, 2, E=e, F=f, acc=acc, init=init))
    for s in SC:
        add(3, None, None, s, "ind", "gpi", rid(arch, seed, 3, S=s), baseline=True)
    for e in SC:
        for f in SC:
            for s in SC:
                add(3, e, f, s, "ind", "gpi", rid(arch, seed, 3, S=s))
                for acc, init in (("ind", "psci"), ("ind", "chained"), ("cum", "gpi"), ("cum", "psci"), ("cum", "chained")):
                    add(3, e, f, s, acc, init, rid(arch, seed, 3, e, f, s, acc, init))
    assert len(C) == 207, len(C)
    run_ids = {r.run_id for r in runs_for(arch, seed)}
    assert all(c["run_id"] in run_ids for c in C)
    return C
