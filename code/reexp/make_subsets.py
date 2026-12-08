"""Generate nested + stratified subsets for every seed and stage (protocol section 2).

For each (seed, stage): images are stratified by dominant class (most instances; ties -> smaller class id).
Within each stratum, images are shuffled and the k-th gets position (k + u_stratum) / n_stratum, where u_stratum
is drawn per stratum. Sorting all images by position gives one order; Small/Medium/Large are its first 500/2000/4000
images, so Small ⊂ Medium ⊂ Large and every prefix keeps the stratum proportions.

Outputs (shared by both architectures):
    subsets/seed{s}/{stage}_order.txt         full pool order (image basenames)
    subsets/seed{s}/{stage}_{S|M|L}.txt       subset image basenames
    subsets/test_{stage}.txt                  test-set image basenames
    subsets/subset_stats.csv                  n_images and per-class instance counts per subset
"""

import csv
import hashlib
from collections import Counter
from pathlib import Path

import numpy as np

from config import NAMES, SCALES, SEEDS, STAGES, SUBSET_DIR, pool_dir, test_dir


def list_images(d: Path):
    return sorted(p.name for p in (d / "images").iterdir() if p.suffix.lower() == ".jpg")


def class_counts(d: Path, name: str) -> Counter:
    c = Counter()
    for line in (d / "labels" / f"{Path(name).stem}.txt").read_text().splitlines():
        if line.strip():
            c[int(line.split()[0])] += 1
    return c


def dominant(c: Counter) -> int:
    if not c:
        return -1
    m = max(c.values())
    return min(k for k, v in c.items() if v == m)


def md5(p: Path) -> str:
    return hashlib.md5(p.read_bytes()).hexdigest()


def ordered_pool(stage: str, seed: int, counts: dict) -> list:
    rng = np.random.default_rng([seed, STAGES.index(stage)])
    strata = {}
    for n in sorted(counts):
        strata.setdefault(dominant(counts[n]), []).append(n)
    keyed = []
    for s in sorted(strata):
        members = list(strata[s])
        rng.shuffle(members)
        u = rng.random()
        n_s = len(members)
        keyed += [((k + u) / n_s, s, name) for k, name in enumerate(members)]
    keyed.sort()
    return [name for _, _, name in keyed]


def main():
    SUBSET_DIR.mkdir(parents=True, exist_ok=True)

    # Leakage check: no train-pool image may appear (by content) in any test set.
    test_hashes = {}
    for st in STAGES:
        names = list_images(test_dir(st))
        (SUBSET_DIR / f"test_{st}.txt").write_text("\n".join(names) + "\n")
        for n in names:
            test_hashes.setdefault(md5(test_dir(st) / "images" / n), []).append(f"val_{st}/{n}")
    leaks = []
    for st in STAGES:
        for n in list_images(pool_dir(st)):
            h = md5(pool_dir(st) / "images" / n)
            if h in test_hashes:
                leaks.append((f"train_{st}/{n}", test_hashes[h]))
    if leaks:
        (SUBSET_DIR / "LEAKS.txt").write_text("\n".join(f"{a}\t{b}" for a, b in leaks) + "\n")
    assert not leaks, f"{len(leaks)} train-pool images also appear in a test set (see LEAKS.txt)"
    print("leakage check passed: no pool image appears in any test set")

    rows = []
    for st in STAGES:
        names = list_images(pool_dir(st))
        counts = {n: class_counts(pool_dir(st), n) for n in names}
        for seed in SEEDS:
            out = SUBSET_DIR / f"seed{seed}"
            out.mkdir(exist_ok=True)
            order = ordered_pool(st, seed, counts)
            assert sorted(order) == names
            (out / f"{st}_order.txt").write_text("\n".join(order) + "\n")
            for sc, n_img in SCALES.items():
                sub = order[:n_img]
                (out / f"{st}_{sc}.txt").write_text("\n".join(sub) + "\n")
                inst = Counter()
                for n in sub:
                    inst.update(counts[n])
                rows.append(dict(seed=seed, stage=st, scale=sc, n_images=len(sub), pool_size=len(names),
                                 frac_of_pool=round(len(sub) / len(names), 4), n_instances=sum(inst.values()),
                                 **{f"inst_{NAMES[c]}": inst.get(c, 0) for c in range(len(NAMES))}))
    with open(SUBSET_DIR / "subset_stats.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote subsets for seeds {SEEDS} to {SUBSET_DIR}")


if __name__ == "__main__":
    main()
