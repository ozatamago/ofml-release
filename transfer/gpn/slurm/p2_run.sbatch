#!/bin/bash
# Section 6.2, one run of a GP surrogate model on one true function (1 GPU): 16 particle populations x 2,048 particles,
# 16 sweeps per move in the target stage, IVR, 200 target observations, deterministic GPU operations of XLA.
# OFML-GPN: the source data D_0 are assimilated by tempering (96 sweeps per stage) in a first process, and the target
# observations in a second process.  Independent-GPN: the target observations only.
#   cd <repository>/transfer/gpn
#   sbatch --export=ALL,OFML_ROOT=<repository>,MODEL=ofml,REP=00,OUT=<output directory> slurm/p2_run.sbatch   (MODEL=ofml|indep)
#SBATCH --job-name=gpn_p2
#SBATCH --partition=all
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=96G
#SBATCH --time=04:10:00
#SBATCH --no-requeue
set -uo pipefail
: "${OFML_ROOT:?set OFML_ROOT to the repository root}" "${MODEL:?}" "${REP:?}" "${OUT:?}"
case "$MODEL" in ofml|indep) ;; *) echo "bad MODEL"; exit 2;; esac
cd "$OFML_ROOT/transfer/gpn"
PY=${PY:-python}
R=runs
ISLANDS=${ISLANDS:-16}; PARTICLES=${PARTICLES:-2048}
[ -e "$OUT/target/$MODEL/rep_$REP" ] && { echo "output exists: $OUT/target/$MODEL/rep_$REP"; exit 3; }
[ -e "$OUT/source/$MODEL/rep_$REP" ] && { echo "output exists: $OUT/source/$MODEL/rep_$REP"; exit 3; }
mkdir -p "$OUT"
echo "model=$MODEL rep=$REP start=$(date -Is) gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader)"
export JAX_PLATFORMS=cuda JAX_ENABLE_X64=true PYTHONPATH=$PWD PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1
export OFML_SLOTS_AUDIT_N=
export XLA_FLAGS=--xla_gpu_deterministic_ops=true
SRCOPT=""
if [ "$MODEL" = ofml ]; then
  /usr/bin/time -f "wall_s=%e" $PY -u -m bench.variants.o36_source trial \
    --design $R/p2_design/design.json --problem $R/p2_main/problems/rep_$REP.npz \
    --kernel block --save-endpoint --islands $ISLANDS --particles-per-island $PARTICLES --out "$OUT/source"
  rc=$?
  [ $rc -eq 0 ] || exit $rc
  SRCOPT="--source-mode tempered --source-endpoint $OUT/source/ofml/rep_$REP"
fi
/usr/bin/time -f "wall_s=%e" $PY -u -m bench.variants.p2_slots_production \
  --platform gpu --model $MODEL --kernel o41 \
  --design $R/p2_design/design.json --problem $R/p2_main/problems/rep_$REP.npz \
  $SRCOPT --out "$OUT/target" \
  --grid 64 --islands $ISLANDS --particles-per-island $PARTICLES \
  --sweeps 16 --segment-length 8 --slot-width 16 --chunk-mb 4096 --stop-on-nonfinite-proposal ${EXTRA:-}
rc=$?
echo "rc=$rc end=$(date -Is)"
exit $rc
