#!/usr/bin/env bash
# Regenerate the tables, figures and appendix values of Sections 6.2 and 6.3 from the published run records and
# compare them with the paper. CPU only; about 1 minute. Outputs: outputs/tables, outputs/figures, and the printed log.
# usage: bash scripts/reproduce_paper.sh            (set PY to choose the Python interpreter)
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
PY=${PY:-python}
export JAX_PLATFORMS=cpu

echo "== Section 6.2: NRMSE curves of the six surrogate models on the 40 true functions; exclusion decisions"
cd "$ROOT/transfer/analysis"
$PY make_p2_curves.py
echo "== Section 6.2: tab:exp-transfer, tab:gpm-paired, fig:exp-transfer"
$PY make_exp62.py > /dev/null
echo "== Section 6.2: tab:gpm-exclusion, 95% coverage (sec:gpm-diagnostics), run times and totals (Appendix G)"
$PY p2_appendix_values.py
echo "== Section 6.2: distance of the inputs of the target protocols from the inputs of the source protocols (sec:gpm-bench)"
$PY p2_input_distance.py | grep -E "^type (C1\+C2|M|terminal)"
echo "== Section 6.2: fig:exp-protocols"
$PY plot_protocols.py --lang en > /dev/null

echo "== Section 6.3: tab:acq-paired"
cd "$ROOT/acquisition"
$PY analyze_w16u.py runs/2026-11-04_main --ens-dir ../prestage/prod_eval_fz/s04/ens \
    --outdir runs/2026-11-04_main/analysis_s04 > /dev/null
$PY make_table_obj2_paired.py runs/2026-11-04_main analysis_s04 > /dev/null
echo "== Section 6.3: values of fig:exp-acquisition (b) quoted in the text"
$PY fig_acquisition_values.py | tail -3
echo "== Section 6.3: tab:acq-ens-settings"
$PY table_acq_ens_settings.py
echo "== Section 6.3: tab:acq-sd-err"
$PY sd_err_calibration.py runs/2026-11-04_main "$ROOT/acquisition/runs/prestage/prod_eval_fz/s04/ens" | tail -8
echo "== Section 6.3: fig:exp-acquisition, fig:exp-acq-protocols"
$PY make_fig_obj2_f4p_v2.py runs/2026-11-04_main --ens-dir runs/prestage/prod_eval_fz/s04/ens \
    --ens-label "selected setting" --lang en --out "$ROOT/outputs/figures/fig_obj2_v2_s04" > /dev/null
$PY plot_protocols_w16u.py --lang en > /dev/null

cd "$ROOT"
echo "== Appendix G: median run times of Section 6.3"
$PY scripts/table_repro_time.py
echo "== Comparison of the .tex tables with the paper"
$PY scripts/compare_tables.py
echo "figures: $(ls outputs/figures/*.pdf | xargs -n1 basename | tr '\n' ' ')"
