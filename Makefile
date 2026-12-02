PYTHON ?= python

.PHONY: install doctor serve test smoke
install:
	$(PYTHON) -m pip install -e '.[ml,dev]'
doctor:
	$(PYTHON) -m nutrivision.cli doctor
serve:
	$(PYTHON) -m nutrivision.cli serve --reload
test:
	$(PYTHON) -m unittest discover -s tests -v
smoke:
	TF_NUM_INTRAOP_THREADS=2 TF_NUM_INTEROP_THREADS=2 $(PYTHON) -m tests.smoke_training
