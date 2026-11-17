# VIGIL: graph-coloring masked inference for label-free detection and localization of stealthy false data injection attacks

VIGIL detects and localizes false data injection attacks (FDIAs) on the IoT telemetry of a
power grid without attack labels in training or calibration. A proper coloring of the grid
graph decides which buses are hidden in each pass, so every bus is predicted from the current
telemetry of its neighbors and its own history without seeing itself; a closed-form ridge
base carries the prediction and a graph network adds a correction and heteroscedastic
variances (VIGIL-linear is the ridge base alone). Prediction residuals become split-conformal
p-values, which give a finite-sample bound on the false alarm rate, and bus-level conformal
p-values feed the Benjamini-Hochberg procedure for localization.

This repository regenerates every number, table, and figure of the accompanying article from
scratch: one year of AC power flow on the IEEE 14-, 57-, and 118-bus systems driven by
SimBench profiles, seven attack families and persistent or ramped attack episodes, VIGIL and
its variants, ten baselines, and every experiment of the article.

## Installation

Python 3.10 or newer on Linux; a CPU is sufficient.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

`requirements.txt` pins the versions used for the article (Python 3.13, PyTorch 2.15,
pandapower 3.5.6, SimBench 1.6.3). A CPU-only PyTorch wheel works equally well.

## Quick start

```bash
make test     # unit tests (a few seconds)
make quick    # IEEE 14, ten simulated weeks, one seed, short training (about 4 minutes)
```

`make quick` writes to `data/quick/` and `results_quick/` and never touches the results of
the article.

## Full pipeline

```bash
make all      # data, train, experiments, score, evaluate, assets
```

or step by step:

| Target | Scripts | What they do |
|---|---|---|
| `make data` | `01_generate_data.py`, `02_build_datasets.py`, `03_build_extended_attacks.py` | one year of AC power flow per system (35,136 steps), splits, attack sets F1 to F5, the sensitivity and localization sets, F1R, F6, and the persistent and ramped episodes |
| `make train` | `04_select_models.py`, `05_train_main.py` | validation runs of VIGIL, VIGIL-linear, BDD, and Isolation Forest; five seeds of the selected configurations, scored on every test set |
| `make experiments` | `06_train_experiments.py --worker` (two workers) | VIGIL-GNN, the ablation on IEEE 118, the six learned baselines trained with the budget of VIGIL and tuned per system, and the chronological split |
| `make score` | `07_score_models.py` | FASE selection and the scores of every final model on the extended sets |
| `make evaluate` | `08_compute_metrics.py`, `09_loss_efficiency.py` | all metrics of the article, telemetry loss, and computational cost |
| `make assets` | `10_build_paper_assets.py` | tables, figures, plot data, and result macros of the article in `results/latex/` |

On a machine with two CPU cores, `make data` takes about 22 minutes (17 to 19 ms per power
flow), training VIGIL on IEEE 118 takes about 11 minutes per seed on one core, and the jobs
of `make experiments` take about 12 CPU hours in total (about 6 hours with two workers).
Every script caches trained models and scores under `data/cache/` (about 5 GB) and skips
finished work, so an interrupted run resumes where it stopped.

## Repository layout

```
configs/            default.yaml (all settings), selection.yaml (validation runs),
                    experiments.yaml (equal-budget baselines, ablation, drift study), quick.yaml
src/vigil/          data/ (grid, measurements, attacks, episodes, splits),
                    models/ (vigil.py, baselines/), conformal.py, localization.py, metrics.py,
                    train.py, evaluate.py, utils.py
scripts/            01 to 10, the pipeline steps in order
tests/              attacks (AC consistency), episodes, KCL identities and projection,
                    conformal validity, coloring and the leave-color-out property
results/            small CSV and JSON files behind every number of the article
```

## Results files

| File | Content |
|---|---|
| `results/data_stats_*.json`, `results/dataset_stats_*.json`, `results/attack_stats_*.json` | power flow, telemetry, split, and attack set statistics per system |
| `results/selection/`, `results/selection.csv`, `results/selected.json` | validation runs of VIGIL, VIGIL-linear, BDD, and Isolation Forest, and the selected configurations |
| `results/selection_baselines/` | validation runs of FASE and of the learned baselines (three configurations per system) |
| `results/metrics/detection.csv`, `family.csv`, `bootstrap.csv` | detection per method, system, and seed; per attack family; day-block bootstrap of AUROC differences |
| `results/metrics/bands.csv`, `fpr_bands.json`, `calibration.csv`, `operator.csv` | false positive rate bands, calibration curves, alarms per day, and positive predictive values |
| `results/metrics/localization*.csv` | bus-level precision, recall, F1, FDR, empty sets, and clean-step behavior |
| `results/metrics/episodes*.csv` | persistent and ramped attacks, step by step |
| `results/metrics/chrono*.csv` | chronological split with fixed and rolling calibration |
| `results/metrics/ablation.csv`, `sensitivity.csv`, `mechanism.csv`, `stealth.csv`, `selection_nll.csv`, `nll_compare.csv` | ablation on IEEE 118, sensitivity to attack magnitude, residuals per channel type, total-variation bound, and label-free model selection |
| `results/metrics/telemetry_loss.csv`, `efficiency.csv` | telemetry loss and gateway outages, and computational cost on IEEE 118 |
| `results/latex/` | tables, figures, plot data, and result macros generated from the files above |

## Reproducibility

All randomness is seeded: profile assignment (`data.profile_seed`), noise (`data.noise_seed`),
attacks (`data.attack_seed`), and model seeds 0 to 4. Results are deterministic on one machine
with one PyTorch thread per process. The test split is scored once, with the configurations in
`results/selected.json` and `results/selection_baselines/`.

## License and citation

MIT license (see `LICENSE`). Citation metadata is in `CITATION.cff`.
