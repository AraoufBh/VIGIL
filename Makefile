PY ?= python3
WORKERS ?= 2
export PYTHONWARNINGS = ignore

.PHONY: all data train experiments score evaluate assets test quick clean-quick

all: data train experiments score evaluate assets

data:
	$(PY) scripts/01_generate_data.py case118 & $(PY) scripts/01_generate_data.py case14 case57; wait
	$(PY) scripts/02_build_datasets.py
	$(PY) scripts/03_build_extended_attacks.py

train:
	$(PY) scripts/04_select_models.py --shard 0/$(WORKERS) & $(PY) scripts/04_select_models.py --shard 1/$(WORKERS); wait
	$(PY) scripts/04_select_models.py --summarize
	$(PY) scripts/05_train_main.py --shard 0/$(WORKERS) & $(PY) scripts/05_train_main.py --shard 1/$(WORKERS); wait

experiments:
	$(PY) scripts/06_train_experiments.py --worker & $(PY) scripts/06_train_experiments.py --worker; wait

score:
	$(PY) scripts/07_score_models.py --fase-select
	$(PY) scripts/07_score_models.py

evaluate:
	$(PY) scripts/08_compute_metrics.py
	$(PY) scripts/09_loss_efficiency.py loss
	$(PY) scripts/09_loss_efficiency.py loss --merge
	$(PY) scripts/09_loss_efficiency.py efficiency

assets:
	$(PY) scripts/10_build_paper_assets.py

test:
	$(PY) -m pytest -q

quick:
	VIGIL_QUICK=1 $(PY) scripts/01_generate_data.py
	VIGIL_QUICK=1 $(PY) scripts/02_build_datasets.py
	VIGIL_QUICK=1 $(PY) scripts/04_select_models.py
	VIGIL_QUICK=1 $(PY) scripts/04_select_models.py --summarize
	VIGIL_QUICK=1 $(PY) scripts/05_train_main.py
	VIGIL_QUICK=1 $(PY) scripts/08_compute_metrics.py --only detection
	@echo "quick run finished: see results_quick/metrics/detection.csv"

clean-quick:
	rm -rf data/quick results_quick
