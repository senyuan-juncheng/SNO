PYTHON = python
DATASET_SCRIPT = generate_dataset.py
FFDNN_SCRIPT = run_ffdnn.py
FFBNN_SCRIPT = run_ffbnn.py
SNO_SCRIPT = run_sno.py

TRIAL_START ?= 1
TRIAL_END ?= 50
TRIALS = $(shell seq $(TRIAL_START) $(TRIAL_END))

OPERATORS ?= linear cam single_index multiple_index quadratic complex_quadratic dynamical1 dynamical2

.PHONY: dataset ffdnn ffbnn sno all

dataset:
	for op in $(OPERATORS); do \
		for t in $(TRIALS); do \
			s=$$((10 * $$t)); \
			echo "Running dataset: operator=$$op trial=$$t seed=$$s"; \
			$(PYTHON) $(DATASET_SCRIPT) --seed $$s --operator $$op; \
		done; \
	done

ffdnn:
	for op in $(OPERATORS); do \
		for t in $(TRIALS); do \
			s=$$((10 * $$t)); \
			echo "Running ffdnn: operator=$$op trial=$$t seed=$$s"; \
			$(PYTHON) $(FFDNN_SCRIPT) --seed $$s --operator $$op; \
		done; \
	done

ffbnn:
	for op in $(OPERATORS); do \
		for t in $(TRIALS); do \
			s=$$((10 * $$t)); \
			echo "Running ffbnn: operator=$$op trial=$$t seed=$$s"; \
			$(PYTHON) $(FFBNN_SCRIPT) --seed $$s --operator $$op; \
		done; \
	done

sno:
	for op in $(OPERATORS); do \
		for t in $(TRIALS); do \
			s=$$((10 * $$t)); \
			echo "Running sno: operator=$$op trial=$$t seed=$$s"; \
			$(PYTHON) $(SNO_SCRIPT) --seed $$s --operator $$op; \
		done; \
	done

all: ffdnn ffbnn sno
