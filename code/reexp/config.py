"""Shared configuration for the stage-wise re-experiment (reexperiment_protocol.md)."""

from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
REEXP = REPO / "reexp"
MOCS_YOLO = REEXP / "mocs_stage"  # built by build_dataset.py from the official MOCS split

STAGES = ["earthmoving", "foundation", "superstructure"]  # stage 1, 2, 3
STAGE_ABBR = {"earthmoving": "E", "foundation": "F", "superstructure": "S"}
SCALES = {"S": 500, "M": 2000, "L": 4000}
SEEDS = [0, 1, 2]

NAMES = [
    "Worker", "Static crane", "Hanging head", "Crane", "Roller", "Bulldozer", "Excavator",
    "Truck", "Loader", "Pump truck", "Concrete mixer", "Pile driving", "Other vehicle",
]

SUBSET_DIR = REEXP / "subsets"  # per-seed image lists (shared by both architectures)
DATA_DIR = REEXP / "data"  # symlinked per-train-set / per-test-set dataset dirs + yaml
RUNS_DIR = REEXP / "runs"  # training outputs per architecture
RESULTS_DIR = REEXP / "results"  # per-run result json + per-class AP csv


def pool_dir(stage: str) -> Path:
    return MOCS_YOLO / f"train_{stage}"


def test_dir(stage: str) -> Path:
    return MOCS_YOLO / f"val_{stage}"


# Training recipes: identical across all conditions within an architecture.
RECIPES = {
    "yolo11": dict(
        weights="yolo11n.pt",
        train=dict(
            optimizer="SGD", lr0=0.01, lrf=0.01, momentum=0.937, weight_decay=5e-4, warmup_epochs=3.0,
            epochs=100, batch=16, imgsz=640,
        ),
        eval_batch=32,
    ),
    "rtdetr": dict(
        weights="rtdetr-l.pt",
        train=dict(
            optimizer="AdamW", lr0=1e-4, lrf=0.01, momentum=0.937, weight_decay=1e-4, warmup_epochs=3.0,
            epochs=72,  # RT-DETR paper schedule; pilot loss flat after ~70 epochs
            batch=16,  # same effective batch as 8 (nbs=64 gradient accumulation); ~9.5 GB with compile
            imgsz=640,
        ),
        # Speed (benchmark 2026-11-18, RTX 4080 SUPER): epoch time -37% vs batch 8 + deterministic.
        # RT-DETR is not bit-reproducible on CUDA anyway (grid_sampler backward), so deterministic mode buys nothing.
        train_extra=dict(deterministic=False, compile="default"),
        eval_batch=16,
    ),
}

# Fixed for every run (no validation-driven selection; last.pt is the final model).
COMMON_TRAIN = dict(
    val=False, patience=0, save_period=-1, plots=False, deterministic=True, amp=True,
    workers=8, cache=False, exist_ok=True, verbose=False,
)
