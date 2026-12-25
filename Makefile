PYTHON ?= python3
PYPATH = core/tier0_glyphlang/src:core/tier1_scicyber/src:core/tier2_shamanic_harness/src:apps/dialectic-lab/src:apps/singing-circle/src:apps/confederacy-sim/src

.PHONY: install lint test check bench clean

install:
	$(PYTHON) -m pip install -e core/tier0_glyphlang -e core/tier1_scicyber -e core/tier2_shamanic_harness -e apps/dialectic-lab -e apps/singing-circle

lint:
	$(PYTHON) tools/ast_lint.py

test:
	PYTHONPATH=$(PYPATH) $(PYTHON) -m unittest discover -s core/tier0_glyphlang/tests -p "test_*.py" -v
	PYTHONPATH=$(PYPATH) $(PYTHON) -m unittest discover -s core/tier1_scicyber/tests -p "test_*.py" -v
	PYTHONPATH=$(PYPATH) $(PYTHON) -m unittest discover -s core/tier2_shamanic_harness/tests -p "test_*.py" -v
	PYTHONPATH=$(PYPATH) $(PYTHON) -m unittest discover -s apps/dialectic-lab/tests -p "test_*.py" -v
	PYTHONPATH=$(PYPATH) $(PYTHON) -m unittest discover -s apps/confederacy-sim/tests -p "test_*.py" -v
	PYTHONPATH=$(PYPATH) $(PYTHON) -m unittest discover -s apps/singing-circle/tests -p "test_*.py" -v

bench:
	$(PYTHON) tools/run_sustainability_bench.py --epochs 1000 --out sweeps/sustainability_1000_report.json

check: lint
	PYTHONHASHSEED=0 $(MAKE) test
	PYTHONHASHSEED=random $(MAKE) test

clean:
	find . -type d -name "__pycache__" -exec rm -rf {} +
