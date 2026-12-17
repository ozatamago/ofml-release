#!/bin/bash
# Section 6.2: one deep-ensemble run per array task (one CPU thread, torch.compile on, the selected hyperparameters
# runs/hpo_2026-11-05_wide/selected_<method>.json, T = 200).
#   cd <repository>/transfer/ensembles
#   sbatch --array=0-159 --export=ALL,OFML_ROOT=<repository>,OUT=<output directory> slurm/p2_ens.sbatch
# task k -> method METHODS[k / 40], true function k % 40.
#SBATCH --partition=all
#SBATCH --cpus-per-task=1
#SBATCH --time=2-00:00:00
set -euo pipefail
cd "${OFML_ROOT:?set OFML_ROOT to the repository root}"/transfer/ensembles
: "${OUT:?}"
METHODS=(sharedcell dagnn_cat ofml shared)
K=${SLURM_ARRAY_TASK_ID}
M=${METHODS[$((K / 40))]}; R=$((K % 40))
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
G=../gpn/runs
${PY:-python} -u p2_run.py --method "${M}" --design $G/p2_design/design.json \
  --problem "$(printf "$G/p2_main/problems/rep_%02d.npz" "$R")" --out "${OUT}" \
  --config "runs/hpo_2026-11-05_wide/selected_${M}.json" --device cpu --threads 1 --compile 1 --skip-existing
