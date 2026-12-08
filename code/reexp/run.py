"""Train + evaluate the run plan (protocol sections 4-7). Restartable; several workers can share one plan.

Usage (from the repo root so the local ultralytics package is used):
    python reexp/run.py --arch yolo11 --seeds 0 1 2 --gpu 0
    python reexp/run.py --arch yolo11 --seeds 0 --gpu 0 --only yolo11_s0_st1_E-L_ind_gpi
    python reexp/run.py --arch rtdetr --seeds 0 --gpu 1 --only rtdetr_s0_st1_E-S_ind_gpi --epochs 2 --tag smoke

Per run:
  1. build (once) a symlinked dataset dir for its training set and a yaml; val -> current-stage test set (Ultralytics
     always validates the final epoch; that number is never used for selection).
  2. train from COCO weights (GPI) or the source run's last.pt (PSCI / Chained); verify args.yaml.
  3. delete best.pt, evaluate last.pt on all three stage test sets, write results/<arch>/<run_id>.json + per-class csv.
"""

import argparse
import json
import math
import os
import shutil
import socket
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # local ultralytics package, not site-packages
from config import (COMMON_TRAIN, DATA_DIR, NAMES, RECIPES, RESULTS_DIR, RUNS_DIR, STAGE_ABBR, STAGES, SUBSET_DIR,
                    pool_dir, test_dir)
from plan import runs_for


def read_list(p):
    return Path(p).read_text().split()


def atomic_dir(final: Path, build):
    """Create directory `final` via build(tmp) + rename, safe against concurrent workers."""
    if final.exists():
        return final
    tmp = final.with_name(f".{final.name}.{os.getpid()}.tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    build(tmp)
    try:
        tmp.rename(final)
    except OSError:  # another worker won
        shutil.rmtree(tmp, ignore_errors=True)
    return final


def link_images(dst: Path, items):
    (dst / "images").mkdir()
    (dst / "labels").mkdir()
    for src_dir, name in items:
        os.symlink(src_dir / "images" / name, dst / "images" / name)
        os.symlink(src_dir / "labels" / f"{Path(name).stem}.txt", dst / "labels" / f"{Path(name).stem}.txt")


def test_set(stage: str) -> Path:
    return atomic_dir(DATA_DIR / f"test_{stage}",
                      lambda d: link_images(d, [(test_dir(stage), n) for n in read_list(SUBSET_DIR / f"test_{stage}.txt")]))


def train_set(seed: int, parts) -> Path:
    key = f"s{seed}_" + "+".join(f"{STAGE_ABBR[st]}-{sc}" for st, sc in parts)

    def build(d):
        items, seen = [], set()
        for st, sc in parts:  # cumulative = union of the stage subsets (an image in two stages appears once)
            for n in read_list(SUBSET_DIR / f"seed{seed}" / f"{st}_{sc}.txt"):
                if n not in seen:
                    seen.add(n)
                    items.append((pool_dir(st), n))
        link_images(d, items)

    return atomic_dir(DATA_DIR / "train" / key, build)


def write_yaml(path: Path, train: Path, val: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    names = "\n".join(f"  {i}: {n}" for i, n in enumerate(NAMES))
    path.write_text(f"path: {DATA_DIR}\ntrain: {train}/images\nval: {val}/images\nnames:\n{names}\n")
    return path


def n_instances(d: Path):
    return sum(1 for f in (d / "labels").iterdir() for line in f.read_text().splitlines() if line.strip())


def model_cls(arch):
    from ultralytics import RTDETR, YOLO

    return RTDETR if arch == "rtdetr" else YOLO


def run_dir(r, root):
    return root / r.arch / f"seed{r.seed}" / r.run_id


def write_atomic(path: Path, text: str):
    """Write via a temp file + fsync + rename so a host crash cannot leave an empty or partial file."""
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def train_done(r, root):
    """TRAIN_DONE.json exists and parses (an empty file left by a host crash counts as not done -> retrain)."""
    try:
        json.loads((run_dir(r, root) / "TRAIN_DONE.json").read_text())
        return True
    except (FileNotFoundError, ValueError):
        return False


def cooldown():
    """Pause between runs for the number of seconds in reexp/COOLDOWN_SEC (re-read every time; missing -> 0)."""
    try:
        sec = int((Path(__file__).resolve().parent / "COOLDOWN_SEC").read_text().split()[0])
    except (FileNotFoundError, ValueError, IndexError):
        sec = 0
    if sec > 0:
        print(f"----- [{time.strftime('%H:%M:%S')}] cooldown {sec}s", flush=True)
        time.sleep(sec)


def train_run(r, recipe, root, device):
    out = run_dir(r, root)
    shutil.rmtree(out, ignore_errors=True)  # partial run from a crash -> restart from scratch
    cur = STAGES[r.stage - 1]
    tr = train_set(r.seed, r.train_parts)
    data = write_yaml(DATA_DIR / "yaml" / f"train_{tr.name}.yaml", tr, test_set(cur))
    if r.source:
        weights = run_dir(r, root).parent / r.source / "weights" / "last.pt"
        assert weights.exists(), f"source checkpoint missing: {weights}"
    else:
        weights = Path(recipe["weights"])
    hp = recipe["train"]
    common = {**COMMON_TRAIN, **recipe.get("train_extra", {})}
    t0 = time.time()
    model = model_cls(r.arch)(str(weights))
    model.train(data=str(data), project=str(out.parent), name=out.name, seed=r.seed, device=device,
                **hp, **common)
    train_time = time.time() - t0

    import yaml

    args = yaml.safe_load((out / "args.yaml").read_text())
    for k in ("optimizer", "lr0", "lrf", "momentum", "weight_decay", "epochs", "batch", "imgsz", "warmup_epochs"):
        assert args[k] == hp[k], f"args.yaml {k}={args[k]} != {hp[k]}"
    assert args["val"] is False and args["seed"] == r.seed
    assert args["deterministic"] == common["deterministic"] and args["compile"] == common.get("compile", False)
    (out / "weights" / "best.pt").unlink(missing_ok=True)  # only last.pt is a valid final model
    n_img = len(os.listdir(tr / "images"))
    batches = math.ceil(n_img / hp["batch"]) * hp["epochs"]
    meta = dict(
        source_run_id=r.source, source_ckpt=str(weights), train_set=tr.name, n_train_images=n_img,
        n_train_instances=n_instances(tr), total_iterations=batches,
        optimizer_steps=batches // max(round(64 / hp["batch"]), 1), train_time_sec=round(train_time, 1),
        **{k: args[k] for k in ("optimizer", "lr0", "lrf", "momentum", "weight_decay", "epochs", "batch", "imgsz",
                                 "warmup_epochs", "amp", "deterministic", "compile")},
        host=socket.gethostname(), finished=time.strftime("%Y-%m-%d %H:%M:%S"),
    )
    os.sync()  # weights must be on disk before TRAIN_DONE says they are
    write_atomic(out / "TRAIN_DONE.json", json.dumps(meta, indent=1))
    return meta


def eval_run(r, recipe, root, device, results_dir):
    out = run_dir(r, root)
    meta = json.loads((out / "TRAIN_DONE.json").read_text())
    model = model_cls(r.arch)(str(out / "weights" / "last.pt"))
    row = dict(run_id=r.run_id, arch=r.arch, seed=r.seed, stage=r.stage, E_scale=r.E, F_scale=r.F, S_scale=r.S,
               accumulation=r.acc, init=r.init, **meta)
    per_class = []
    for k, st in enumerate(STAGES, 1):
        ts = test_set(st)
        data = write_yaml(DATA_DIR / "yaml" / f"test_{st}.yaml", ts, ts)
        m = model.val(data=str(data), split="val", imgsz=recipe["train"]["imgsz"], batch=recipe["eval_batch"],
                      device=device, plots=False, save_json=False, verbose=False,
                      project=str(out / "eval"), name=f"S{k}", exist_ok=True)
        row[f"mAP50_S{k}"] = float(m.box.map50)
        row[f"mAP50-95_S{k}"] = float(m.box.map)
        for i, c in enumerate(m.box.ap_class_index):
            per_class.append(dict(run_id=r.run_id, test_stage=k, class_id=int(c), class_name=NAMES[int(c)],
                                  AP50=float(m.box.ap50[i]), AP50_95=float(m.box.ap[i])))
    results_dir.mkdir(parents=True, exist_ok=True)
    import csv

    with open(results_dir / f"{r.run_id}_perclass.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(per_class[0]))
        w.writeheader()
        w.writerows(per_class)
    write_atomic(results_dir / f"{r.run_id}.json", json.dumps(row, indent=1))
    return row


def lock(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        try:
            pid = int(path.read_text().split()[0])
            os.kill(pid, 0)
            return False  # held by a live worker
        except (ValueError, IndexError, ProcessLookupError, FileNotFoundError):
            path.unlink(missing_ok=True)  # stale lock
            return lock(path)
    os.write(fd, f"{os.getpid()} {socket.gethostname()}".encode())
    os.close(fd)
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", required=True, choices=list(RECIPES))
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--gpu", required=True, help="physical GPU id")
    ap.add_argument("--only", nargs="*", help="run_ids to run (sources must already be trained)")
    ap.add_argument("--stages", type=int, nargs="*", help="restrict to these stages")
    ap.add_argument("--epochs", type=int, help="override epochs (smoke tests only; use with --tag)")
    ap.add_argument("--batch", type=int, help="override batch (smoke tests only; use with --tag)")
    ap.add_argument("--tag", help="write to runs/_<tag> and results/_<tag> instead of the main dirs")
    a = ap.parse_args()
    if (a.epochs or a.batch) and not a.tag:
        sys.exit("--epochs/--batch overrides change the recipe; pass --tag so results stay out of the main dirs")
    # Ultralytics select_device() rewrites CUDA_VISIBLE_DEVICES from `device`, so pass the physical GPU id.
    gpu = int(a.gpu)

    recipe = json.loads(json.dumps(RECIPES[a.arch]))
    if a.epochs:
        recipe["train"]["epochs"] = a.epochs
    if a.batch:
        recipe["train"]["batch"] = a.batch
    root = RUNS_DIR / f"_{a.tag}" if a.tag else RUNS_DIR
    results_dir = (RESULTS_DIR / f"_{a.tag}" if a.tag else RESULTS_DIR) / a.arch

    plan = [r for s in a.seeds for r in runs_for(a.arch, s)]
    if a.only:
        plan = [r for r in plan if r.run_id in a.only]
        assert plan, "no matching run_id"
    if a.stages:
        plan = [r for r in plan if r.stage in a.stages]
    by_id = {r.run_id: r for s in a.seeds for r in runs_for(a.arch, s)}
    failed = set()
    while True:
        pending = [r for r in plan if not (results_dir / f"{r.run_id}.json").exists() and r.run_id not in failed]
        if not pending:
            break
        started = False
        for r in pending:
            if r.source and not train_done(by_id[r.source], root):
                continue
            lk = root / a.arch / "locks" / r.run_id
            if not lock(lk):
                continue
            started = True
            try:
                print(f"\n===== [{time.strftime('%H:%M:%S')}] GPU{a.gpu} {r.run_id} (source={r.source})", flush=True)
                if not train_done(r, root):
                    train_run(r, recipe, root, device=gpu)
                row = eval_run(r, recipe, root, gpu, results_dir)
                print(f"===== done {r.run_id}: " + ", ".join(f"{k}={row[k]:.4f}" for k in row if k.startswith("mAP")),
                      flush=True)
            except Exception as e:  # keep the worker alive; dependants of a failed run stay blocked
                failed.add(r.run_id)
                (root / a.arch / "FAILED").mkdir(parents=True, exist_ok=True)
                (root / a.arch / "FAILED" / r.run_id).write_text(repr(e))
                import traceback

                traceback.print_exc()
                print(f"!!!!! FAILED {r.run_id}: {e!r}", flush=True)
            finally:
                lk.unlink(missing_ok=True)
            cooldown()
            break
        if not started:
            if not any(lock_held(root / a.arch / "locks" / r.run_id) for r in pending):
                blocked = [r.run_id for r in pending]
                print(f"nothing runnable; {len(blocked)} runs blocked (failed sources?). exiting.", flush=True)
                break
            time.sleep(60)


def lock_held(p: Path):
    try:
        os.kill(int(p.read_text().split()[0]), 0)
        return True
    except (FileNotFoundError, ValueError, IndexError, ProcessLookupError):
        return False


if __name__ == "__main__":
    main()
