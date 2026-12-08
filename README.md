# Lifecycle Management of Construction Computer Vision: Stage-wise Dataset Design and Model Updating

Data, results, and code for the paper *Lifecycle Management of Construction Computer Vision: Stage-wise Dataset Design and Model Updating* (Journal of Construction Engineering and Management, under review).

The study emulates three construction stages (Earthmoving, Foundation, Superstructure) with the MOCS dataset and varies, at each stage, the current-stage dataset scale (Small 500 / Medium 2,000 / Large 4,000 images), prior-stage data accumulation (Independent / Cumulative), and model initialization strategy (Generic Initialization / Prior-stage Finetuning / Chained Finetuning). The design comprises 207 configurations per architecture (171 uniquely trained models), each trained with three random seeds for YOLO11n and RT-DETR-L (1,026 training runs).

## What is included

| Folder | Contents |
|---|---|
| `code/reexp/stage_partition/` | MOCS file names assigned to each stage (training pools and test sets) |
| `splits/` | MOCS file names of every training subset and test set, for each seed and stage |
| `results/` | Performance of every run and configuration, per-class AP, ANOVA tables, planned contrasts with verdicts, and the cross-stage evaluation |
| `code/reexp/` | Dataset construction, subset sampling, training/evaluation, and analysis code |

Images, annotations, and trained weights are **not** included. All datasets are specified by MOCS file names, so they can be rebuilt exactly from the original MOCS release (An et al. 2021, *Automation in Construction* 122: 103482), whose images and annotations are available from its authors.

## code/reexp/stage_partition/

The stage partition of MOCS follows Kim and Kim (2026). Each line is a MOCS image file name.

- `train_<stage>.txt`: images of the MOCS training split assigned to each stage (5,226 / 4,754 / 4,369 for Earthmoving / Foundation / Superstructure). Images that show more than one stage appear in every list they belong to.
- `test_<stage>.txt`: images of the MOCS validation split assigned to each stage (1,696 / 442 / 407); these are the stage test sets.
- `removed_train_duplicates.txt`: eight training images whose content also appears in the MOCS validation split. `build_dataset.py` drops them from the training pools (MD5 check), giving pools of 5,224 / 4,751 / 4,366 images.

The annotations of these images are the original MOCS annotations for all 13 categories.

## splits/

Image IDs are MOCS file names.

- `test_<stage>.txt`: test set of each stage (from the MOCS validation split).
- `seed<k>/<stage>_order.txt`: the full training pool of each stage (from the MOCS training split) in a seed-specific order, stratified by each image's dominant class so that every prefix preserves the class proportions.
- `seed<k>/<stage>_{S,M,L}.txt`: the first 500, 2,000, and 4,000 images of that order (Small ⊂ Medium ⊂ Large). The same subsets were used for both architectures.
- `subset_stats.csv`: number of images and object instances per class for every subset.

A Cumulative training set is the union of the selected subsets of all stages up to the current one; an image assigned to more than one stage enters it once.

## results/

Configuration fields used throughout: `stage` (1 Earthmoving, 2 Foundation, 3 Superstructure), `E_scale`, `F_scale`, `S_scale` (S/M/L for each stage), `accumulation` (`ind` Independent, `cum` Cumulative), `init` (`gpi` Generic Initialization, `psci` Prior-stage Finetuning, `chained` Chained Finetuning), and `baseline` (current-stage-only reference).

Metric names:

| Prefix | Meaning |
|---|---|
| `cur_eval_*` | Primary metric on the current-stage test set: AP averaged over the classes with at least 10 instances in that test set (13, 8, and 9 classes for Stages 1–3; see `class_sets.json`) |
| `cur_shared_*` | Robustness check: AP averaged over the six classes shared by all stages (`class_sets.json`) |
| `eval_*_S1/S2/S3`, `shared_*_S1/S2/S3` | The same metrics on each stage's test set (cross-stage evaluation) |
| `cur_mAP*`, `mAP*_S1/S2/S3` | Ultralytics default (all classes present in the test set); for reference only, not used in the paper |

Values are fractions (0–1); the paper reports them in percent and differences in percentage points.

- `summary/all_configurations_mean_sd.csv`: mean and SD over seeds for every uniquely trained model (`unique_or_reused`); Independent configurations with Generic Initialization that share a stage and current-stage scale are one trained model.
- `summary/mean_mAP50_by_configuration.csv`: compact table of mean current-stage mAP50 for all configurations.
- `per_seed/<arch>_runs.csv`: every training run, with its metrics, training-set size, iterations, optimizer settings, and training time (`train_time_sec`).
- `per_seed/<arch>_configurations.csv`: all 207 configurations × 3 seeds, mapped to the run that trained them.
- `per_seed/<arch>_per_class_AP.csv`: AP50 and AP50:95 per class, run, and test set.
- `statistics/<arch>_anova.csv`: ANOVA per stage and metric, with F-test and permutation p-values and partial η². `model`: `Stage1` (scale only), `A` (Data-scale ANOVA: Cumulative configurations; current- and prior-stage scales × initialization), `B` (Accumulation-mode ANOVA: cell means averaged over prior-stage scales; accumulation × initialization × current-stage scale).
- `statistics/<arch>_contrasts.csv`: planned contrasts with estimate, unadjusted 95% CI, and Holm-adjusted p-value (`p_holm`, adjusted within each research question for each architecture, metric, and stage), plus the per-architecture verdict (`verdict_arch`).
- `statistics/contrast_verdicts.csv`: both architectures side by side and the cross-architecture verdict, for the primary (`set = eval`) and shared-class (`set = shared`) metrics.
- `statistics/<arch>_cross_stage_tests.csv`: tests of the cross-stage evaluation: T1 stage distinctness, T2 Cumulative vs Independent on earlier test sets, T3 Cumulative vs stage-specific models.
- `cross_stage/<arch>_cross_stage_matrix.csv`, `cross_stage/<arch>_earlier_stage_performance.csv`: descriptive cross-stage results.

### Research-question families (`rq`)

| `rq` | Contrasts |
|---|---|
| RQ1 | Current-stage dataset scale |
| RQ2 | Cumulative vs Independent; prior-stage scales within Cumulative mode |
| RQ3 | Prior-stage Finetuning vs Generic Initialization and Chained vs Prior-stage Finetuning, within each accumulation mode |
| RQ4 | Interactions: the interaction terms in `<arch>_anova.csv` |
| NL | New-label comparisons: configurations that reuse prior-stage data or models with Small/Medium current-stage data vs the current-stage-only model at Medium and Large (separate Holm family) |

### Verdicts

Per architecture, from mAP50 and mAP50:95 together: `sig+`/`sig-` (both metrics significant after Holm adjustment, same direction); `equivalent` (both 95% CIs within ±1 percentage point and neither metric significant); `negligible` (both CIs within ±1 point but at least one metric significant); `inconclusive` otherwise. Across architectures: `finding (+/-)` (both architectures significant in the same direction), `architecture-specific` (one architecture only), `practically equivalent`, `negligible`, or `inconclusive`. New-label comparisons: `superior` (significantly better under both metrics), `matching` (non-inferior with a 1-point margin, one-sided, Holm-adjusted within the NL family), `inferior`, or `inconclusive`; across architectures, `at least matching` (superior in one, matching in the other) or `differ`. The 1-point margins were set after inspecting the results and are exploratory.

## code/reexp/

Place `reexp/` at the root of an [Ultralytics](https://github.com/ultralytics/ultralytics) v8.3.248 checkout; `run.py` imports that local package.

| Step | Command |
|---|---|
| 1. Build the stage pools and test sets from the original MOCS release and `stage_partition/` (expects `$MOCS_ROOT/images/{train,val}/` and `$MOCS_ROOT/instances_{train,val}.json`) | `MOCS_ROOT=/path/to/MOCS python reexp/build_dataset.py` |
| 2. Sample the nested, stratified subsets (reproduces `splits/`) | `python reexp/make_subsets.py` |
| 3. Train and evaluate every run of one architecture on one GPU (restartable; several workers can share the plan) | `python reexp/run.py --arch yolo11 --seeds 0 1 2 --gpu 0` |
| 4. Collect results and run all analyses | `bash reexp/analysis/run_all.sh` |

Training settings (`config.py`) are fixed within each architecture: YOLO11n uses SGD (lr0 0.01, momentum 0.937, weight decay 5e-4, 100 epochs, batch 16); RT-DETR-L uses AdamW (lr0 1e-4, weight decay 1e-4, 72 epochs, batch 16). There is no validation-based model selection; the final-epoch checkpoint is evaluated and used as the source for finetuning. YOLO11n was trained in deterministic mode. RT-DETR-L was not, because some of its GPU operations are non-deterministic; runs with the same seed are therefore not bit-wise reproducible. The experiments ran on an Intel Core i9-14900K CPU, 128 GB RAM, and two NVIDIA RTX 4080 SUPER 16 GB GPUs, one run per GPU.

Comments in the code refer to sections of the internal experiment protocol; the settings themselves are all in `config.py` and `plan.py`.

## Citation

[TODO: add the citation once the paper is published.]

## License

MIT License (see `LICENSE`). MOCS images and annotations are not covered by this license; see the original MOCS release for their terms of use.
