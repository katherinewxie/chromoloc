# make figures        figures and tables from the source data in results/ (one minute)
# make cortex         everything for the cortex from the raw files (about 30 minutes, 64 cores)
# make cerebellum     everything for the cerebellum from the raw files
# make colocalization needs mpirun, SCRIN 1.1.0 and InSTAnT 1.2.1 (about 1 hour)
PYTHON ?= python
CORES ?= 24
RAW = data/raw
export PYTHONPATH = .

.PHONY: figures test download cortex cerebellum colocalization
figures:
	$(PYTHON) scripts/make_figures_and_tables.py output

test:
	$(PYTHON) -m pytest -q

download:
	for s in cortex cerebellum colocalization; do $(PYTHON) scripts/download.py $$s $(RAW) || exit 1; done

cortex:
	for s in 0 1 2 3; do for r in keep remove strict; do \
	  $(PYTHON) scripts/cortex_1_prepare.py $(RAW)/cortex $$s work/cortex --repeats $$r || exit 1; done; done
	for r in keep remove strict; do \
	  $(PYTHON) scripts/cortex_2_fit.py work/cortex results/cortex --models models/cortex --repeats $$r && \
	  $(PYTHON) scripts/cortex_3_evaluate.py work/cortex results/cortex --models models/cortex --repeats $$r || exit 1; done
	$(PYTHON) scripts/cortex_4_source_data.py work/cortex results/cortex
	for r in keep remove strict; do \
	  for s in 0 1 2 3; do $(PYTHON) scripts/cortex_5_find_pairs.py $(RAW)/cortex $$s work/pairs --repeats $$r || exit 1; done; \
	  $(PYTHON) scripts/cortex_6_evaluate_pairs.py work/pairs results/pairs --model models/cortex/pairs.json --repeats $$r || exit 1; done
	$(PYTHON) scripts/cortex_7_example_cells.py $(RAW)/cortex work/pairs results/pairs
	for s in 0 1 2 3; do $(PYTHON) scripts/cortex_8_candidates.py $(RAW)/cortex $$s work/pairs work/checks || exit 1; done
	$(PYTHON) scripts/cortex_9_checks.py work/pairs work/cortex work/checks results --models models/cortex/models.json

cerebellum:
	for r in 1 2; do $(PYTHON) scripts/cerebellum_1_prepare.py $(RAW)/cerebellum $$r work/cerebellum || exit 1; done
	$(PYTHON) scripts/cerebellum_2_evaluate.py work/cerebellum results/cerebellum --model models/cerebellum/model.json --fit

colocalization:
	for s in GSM9730462 GSM9939628; do \
	  $(PYTHON) scripts/colocalization_1_export.py $(RAW)/colocalization/$$s.parquet work/colocalization/$$s && \
	  sh scripts/colocalization_2_scrin.sh work/colocalization/$$s $(CORES) && \
	  { $(PYTHON) scripts/colocalization_2_instant.py work/colocalization/$$s $(CORES) || test -f work/colocalization/$${s}_instant_p.csv; } || exit 1; done
	$(PYTHON) scripts/colocalization_3_evaluate.py work/colocalization $(RAW)/colocalization/ncbiRefSeqCurated.txt.gz results/colocalization/shares.tsv
