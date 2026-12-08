PY ?= python3

test:
	$(PY) tests/run_tests.py

quick:
	cd experiments && for f in e0_dp_vs_bruteforce e1_baselines e2_structure e3_rounding e4_spiders e5_learning_curves; do $(PY) $$f.py --quick || exit 1; done
	cd experiments && $(PY) e2_fr_search.py --quick
	cd experiments && $(PY) e2_spiders.py --quick
	$(PY) experiments/e6_turbine/run_e6.py --quick
	$(PY) experiments/e6_turbine/data_summary.py

experiments:
	cd experiments && for f in e0_dp_vs_bruteforce e1_baselines e2_structure e3_rounding e4_spiders e5_learning_curves; do $(PY) $$f.py || exit 1; done
	cd experiments && $(PY) e2_fr_search.py
	cd experiments && $(PY) e2_spiders.py
	$(PY) experiments/e6_turbine/run_e6.py
	$(PY) experiments/e6_turbine/run_e6.py --layout line
	$(PY) experiments/e6_turbine/data_summary.py
	cd experiments && $(PY) make_paper_figures.py

.PHONY: test quick experiments
