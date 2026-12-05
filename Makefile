PYTHON ?= python

.PHONY: setup data clean features datasets baselines checks docs test all plan

setup:
	$(PYTHON) -m pip install -r requirements.txt
	$(PYTHON) -m pip install -e .

data:
	$(PYTHON) -m src.pipeline --steps assemble

clean:
	$(PYTHON) -m src.pipeline --steps clean

features:
	$(PYTHON) -m src.pipeline --steps features

datasets:
	$(PYTHON) -m src.pipeline --steps datasets

baselines:
	$(PYTHON) -m src.pipeline --steps baselines

checks:
	$(PYTHON) -m src.pipeline --steps checks

docs:
	$(PYTHON) -m src.pipeline --steps docs

test:
	$(PYTHON) -m pytest -q

plan:
	$(PYTHON) -m src.pipeline --dry-run

all:
	$(PYTHON) -m src.pipeline
	$(PYTHON) -m pytest -q
