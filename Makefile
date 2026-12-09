PYTHON ?= python3

.PHONY: test run clean

test:
	$(PYTHON) verification/test_p9.py 2>&1 | tee results/test_log.txt

run:
	$(PYTHON) experiments/run_experiments.py

clean:
	rm -rf sim/__pycache__ verification/__pycache__ experiments/__pycache__
