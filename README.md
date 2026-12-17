# Object-Flow Machine Learning: Operation-Level Surrogate Modeling for Self-Driving Laboratories

This repository is the official code and run records of the experiments in Sections 6.2 and 6.3 of the paper
**Object-Flow Machine Learning: Operation-Level Surrogate Modeling for Self-Driving Laboratories**
(Yusuke Ozaki, Kazunari Kaizu, Koichi Takahashi; arXiv link to be added).

![OFML overview](docs/overview.png)

Object-Flow Machine Learning (OFML) represents each experimental protocol as a typed directed acyclic graph of
operations, shares one module per operation type across protocols, composes the modules along the graph, and learns
only from terminal measurements. This enables zero-shot transfer to new protocols and adaptation from target
measurements. This repository reproduces every table and figure of the two experiments from the published run
records, and contains the code that produced those records.

## Contents

- [Repository structure](#repository-structure)
- [Requirements](#requirements)
- [Installation](#installation)
- [Reproducing the paper's tables and figures](#reproducing-the-papers-tables-and-figures)
- [Results](#results)
- [Tutorial: small runs of the models](#tutorial-small-runs-of-the-models)
- [Internal names](#internal-names)
- [License](#license)
- [Citation](#citation)

## Repository structure

```
├── transfer/              Section 6.2, transfer across protocols (code, run records, analysis; see transfer/README.md)
├── acquisition/           Section 6.3, acquisition functions and uniform consistency (see acquisition/README.md)
├── src/ofml/              operation modules used by the deep ensembles
├── third_party/gpn_smc/   OFML-GPN engine used by Section 6.3 (copy of the authors' code; see its PROVENANCE.md)
├── lean/                  Lean checks of selected proof steps of the appendix
├── scripts/               reproduce_paper.sh, comparison with the paper, paths, figure style, tutorial check
└── docs/                  figures of this README
```

Each experiment directory has its own README with a file-by-file description, the command for each table and
figure, and the format of the run records. The run records (about 900 MB) are in the repository; checkpoints are not.

Section 6.2 follows the second arXiv version of the paper, in which the external input of a protocol has one
component per first-layer node. The code and run records of Section 6.2 of the first arXiv version are at the git tag
`arxiv-v1`.

## Requirements

| Item | Requirement |
|---|---|
| OS | Linux (tested on Ubuntu 24.04) |
| Python | 3.12 (the paper's runs); >= 3.10 |
| Reproducing tables and figures; deep ensembles | CPU only |
| OFML-GPN, Independent-GPN | NVIDIA GPU with CUDA 12 (JAX 0.10.2); the paper used H100 NVL (Sections 6.2 and 6.3) and Tesla V100 SXM2 (Section 6.3) |
| Time of the paper's runs (median per run) | OFML-GPN 2.4 h and Independent-GPN 24.8 min (Section 6.2), OFML-GPN 28.7 min (Section 6.3), on one GPU; deep ensembles 8.1 min to 13.5 h on one CPU thread |

## Installation

```bash
git clone https://github.com/ozatamago/ofml-release.git
cd ofml-release
python3.12 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
pip install -e .
```

`requirements.txt` pins the versions used for the paper; the `--extra-index-url` option installs the CPU build of
PyTorch (the deep ensembles ran on the CPU). For OFML-GPN, additionally install the CUDA build of JAX:

```bash
pip install "jax[cuda12]==0.10.2"
```

## Reproducing the paper's tables and figures

```bash
bash scripts/reproduce_paper.sh
```

This command regenerates, from the run records only, the tables, figures and appendix values listed below, prints
each value next to the value in the paper, and checks that the `.tex` tables are identical to those of the paper.
It uses the CPU only and takes about 1 minute. Outputs go to `outputs/tables/` and `outputs/figures/`.

| Paper | Script | Details |
|---|---|---|
| Figure 3 (protocols of Section 6.2) | `transfer/analysis/plot_protocols.py` | [transfer/README.md](transfer/README.md) |
| Figure 4 and Table 2 (results of Section 6.2) | `transfer/analysis/make_p2_curves.py`, `make_exp62.py` | [transfer/README.md](transfer/README.md) |
| Numbers in the text of Section 6.2 (paired differences, inputs far from the source inputs) | `transfer/analysis/make_exp62.py`, `p2_input_distance.py` | [transfer/README.md](transfer/README.md) |
| Figure 5 (protocols of Section 6.3) | `acquisition/plot_protocols_w16u.py` | [acquisition/README.md](acquisition/README.md) |
| Figure 6 (results of Section 6.3) and the numbers in its text | `acquisition/make_fig_obj2_f4p_v2.py`, `fig_acquisition_values.py`, `make_table_obj2_paired.py` | [acquisition/README.md](acquisition/README.md) |
| Appendix: tab:gpm-paired, tab:gpm-exclusion, 95% coverage | `transfer/analysis/make_exp62.py`, `p2_appendix_values.py` | [transfer/README.md](transfer/README.md) |
| Appendix: tab:acq-paired, tab:acq-sd-err, tab:acq-ens-settings | `acquisition/` | [acquisition/README.md](acquisition/README.md) |
| Appendix G: run times and total computation | `transfer/analysis/p2_appendix_values.py` (Section 6.2), `scripts/table_repro_time.py` (Section 6.3) | from the run records |

Figures 1 and 2 of the paper are diagrams of the method and of an example protocol, and Table 1 lists the factors of the
experiments; they contain no experimental
results and are not generated here.

## Results

### Section 6.2: transfer across protocols

![Figure 4](docs/fig_transfer.png)

**Figure 4.** NRMSE(t) against the number t of observations added in the target protocols, selected by IVR after the
source data D_0, mean ± standard error over the 27 true functions used for the comparison; solid: GP surrogate models,
dashed: deep-ensemble surrogate models; columns: all 7 target protocols, the 4 serial and the 3 merge target
protocols. Command: `cd transfer/analysis && python make_p2_curves.py && python make_exp62.py`.

**Table 2** (mean over the 27 true functions; bold = best in the column). Command: the same.

| Surrogate model | All: NRMSE(0) | All: NRMSE(T) | All: AULC(T) | Serial: NRMSE(0) | Serial: NRMSE(T) | Serial: AULC(T) | Merge: NRMSE(0) | Merge: NRMSE(T) | Merge: AULC(T) |
|---|---|---|---|---|---|---|---|---|---|
| OFML-GPN | **0.781** | **0.488** | **0.549** | **0.652** | **0.434** | **0.475** | **0.961** | **0.586** | **0.667** |
| Independent-GPN | 1.626 | 0.542 | 0.691 | 1.953 | 0.529 | 0.671 | 1.603 | 0.629 | 0.803 |
| OFML-Ens | 1.050 | 0.583 | 0.769 | 1.124 | 0.662 | 0.808 | 1.170 | 0.620 | 0.867 |
| Shared-DAG-Ens | 1.032 | 0.550 | 0.721 | 1.017 | 0.611 | 0.748 | 1.167 | 0.589 | 0.812 |
| DAGNN-Cat-Ens | 1.110 | 0.636 | 0.821 | 1.138 | 0.735 | 0.882 | 1.245 | 0.669 | 0.903 |
| Shared-Ens | 1.342 | 0.856 | 0.997 | 1.389 | 1.062 | 1.150 | 1.482 | 0.777 | 0.997 |
### Section 6.3: acquisition functions and uniform consistency

![Figure 6](docs/fig_acquisition.png)

**Figure 6.** (a) NRMSE of OFML-GPN (left) and OFML-Ens (right) with four acquisition functions, mean ± standard error
over 16 true functions, against the number of observations including the 8 initial points. (b) With IVR, the maximum
posterior variance, the maximum absolute error of the posterior mean, and the 95% coverage, on the protocols with
(solid) and without (dashed) an initial point. Command:
`cd acquisition && python make_fig_obj2_f4p_v2.py runs/2026-11-04_main --ens-dir runs/prestage/prod_eval_fz/s04/ens --ens-label "selected setting" --lang en --out ../outputs/figures/fig_obj2_v2_s04`.

**Paired differences of AULC(T)** (appendix tab:acq-paired; mean, 95% bootstrap interval, and the number of true
functions on which the first acquisition function has the smaller AULC; the text of Section 6.3 quotes the first row).
Command: see [acquisition/README.md](acquisition/README.md).

| Comparison | OFML-GPN | OFML-Ens |
|---|---|---|
| IVR - Space-filling | -0.166 [-0.206, -0.135], 16/16 | -0.072 [-0.125, -0.022], 13/16 |
| MaxVar - Space-filling | -0.099 [-0.147, -0.048], 14/16 | -0.070 [-0.123, -0.017], 13/16 |
| Random - Space-filling | +0.019 [-0.016, +0.057], 8/16 | +0.058 [+0.017, +0.099], 6/16 |
| IVR - Random | -0.185 [-0.221, -0.153], 16/16 | -0.130 [-0.198, -0.071], 15/16 |
| MaxVar - Random | -0.119 [-0.174, -0.059], 14/16 | -0.128 [-0.198, -0.066], 13/16 |

## Tutorial: small runs of the models

Step 1 uses the CPU only and takes about 5 minutes; step 2 needs a GPU and takes about 5 minutes (measured on one
H100 NVL). Runs are written to `tutorial_runs/` (ignored by git).

**1. Deep ensembles with the paper's settings, shortened (CPU)**

```bash
cd transfer/ensembles
python p2_run.py --method ofml --design ../gpn/runs/p2_design/design.json \
    --problem ../gpn/runs/p2_main/problems/rep_02.npz --T 10 --compile 1 --threads 1 \
    --config runs/hpo_2026-11-05_wide/selected_ofml.json --out ../../tutorial_runs/transfer_ensembles
cd ../../acquisition
python prestage/fz.py w16u_ens.py --reps 0 --policies ivr --config runs/prestage/configs/e5_shallow.json \
    --device cpu --threads 1 --out ../tutorial_runs/acquisition
cd ..
python scripts/check_tutorial.py
```

The first command runs OFML-Ens of Section 6.2 on true function 2 for the first 10 acquisitions (the paper:
`--T 200`). The second runs OFML-Ens of Section 6.3 on true function 0 with IVR and the shallow
reference setting of the appendix (all 92 acquisitions; about 3 minutes; the main text uses `e5_s04.json`, which takes
about 13 hours per run). Both use the paper's settings (one CPU thread; `--compile 1` in Section 6.2; `prestage/fz.py`
in Section 6.3). `check_tutorial.py` compares their error curves with the published run records.
The run records of the deep ensembles of Section 6.2 were produced on Arm CPUs (DGX Spark), and those of Section 6.3 on
x86-64 CPUs. On an x86-64 CPU, the curve of the first command differs from the published record (by up to 0.29 in
NRMSE in our check on a Xeon Gold 6530), because the floating-point operations of the training are ordered
differently and the difference grows during the training; `check_tutorial.py` then reports the difference and requires
equality only for Section 6.3. On an Arm (aarch64) CPU it requires equality for both. Without `--compile 1` or with
more threads the curves also differ.

**2. OFML-GPN with fewer particles (GPU)**

```bash
cd transfer/gpn
export JAX_ENABLE_X64=true PYTHONPATH=$PWD XLA_FLAGS=--xla_gpu_deterministic_ops=true
python -m bench.variants.o36_source trial --design runs/p2_design/design.json \
    --problem runs/p2_main/problems/rep_02.npz --kernel block --save-endpoint \
    --islands 2 --particles-per-island 256 --out ../../tutorial_runs/transfer_gpn/source
python -m bench.variants.p2_slots_production --platform gpu --model ofml --kernel o41 \
    --design runs/p2_design/design.json --problem runs/p2_main/problems/rep_02.npz \
    --source-mode tempered --source-endpoint ../../tutorial_runs/transfer_gpn/source/ofml/rep_02 \
    --out ../../tutorial_runs/transfer_gpn/target --grid 64 --islands 2 --particles-per-island 256 \
    --sweeps 16 --segment-length 8 --slot-width 16 --chunk-mb 4096 --stop-on-nonfinite-proposal --stop 85
cd ../../acquisition
python w16u_gpn.py --reps 0 --policies ivr --particles 1024 --pcn-steps 8 --out ../tutorial_runs/acquisition
cd ..
python scripts/check_tutorial.py --gpu
```

The first two commands run OFML-GPN of Section 6.2 on true function 2 with 2 populations of 256 particles: the first
assimilates the 80 source observations (D_0) by tempering, and the second assimilates 5 target observations selected
by IVR (`--stop 85` = 80 + 5; about 2.5 minutes together). The paper used 16 populations of 2,048 particles and 200
target observations (`--islands 16 --particles-per-island 2048`, no `--stop`; `transfer/gpn/slurm/p2_run.sbatch`).
The third command runs all 92 acquisitions of Section 6.3 (about 2 minutes); the paper used 16384 particles and 96
pCN updates (the defaults), and `--pcn-steps` must be a multiple of 8. With these reduced settings the numbers differ
from the run records, so `check_tutorial.py --gpu` checks only that the runs completed.

**Japanese figures.** The figure scripts accept `--lang ja`. This needs the Harano Aji Gothic font (SIL Open Font
License 1.1, <https://github.com/trueroad/HaranoAjiFonts>): put its OpenType files in `fonts/` (or set
`OFML_JA_FONT_DIR`) and run `python scripts/otf2ttf_haranoaji.py fonts` (`pip install fonttools`). The Japanese
fig:exp-acquisition of the paper was made with `--ens-label 前段階で選んだ設定`.

## Internal names

The file and directory names of the code and the run records keep the names used while the experiments were run.

| Internal name | Meaning |
|---|---|
| `p2` | the experiment of Section 6.2 and its benchmark (one input component per first-layer node) |
| `p1`, `PB-P1-DRAFT` | the benchmark of Section 6.2 in the first arXiv version (all first-layer nodes of a protocol receive the same input); `p1_common.py` defines the protocols, kernels, noise and seeds that `p2` reuses |
| `island` | one of the 16 particle populations of a GP surrogate model in Section 6.2 |
| `slot`, `segment`, `chunk` | units in which the computation of the target stage is batched; they do not change the method |
| `block`, `o41` (option `--kernel`) | the move of the source stage (pCN sweeps with a fixed step size) and of the target stage (trial sweeps, then sweeps with the chosen step size) |
| `C1`, `C2`, `terminal` (operation types) | C, D, and the readout O of the paper |
| `w16u`, `PB-W16U` | the experiment of Section 6.3 and its benchmark family |
| `obj1`, `obj2` (figure and table scripts) | Section 6.2, Section 6.3 |
| `rep_NN` | true function NN |
| `ofml`, `indep` (GPN records), `ofml_gpn`, `indep_gpn` | OFML-GPN, Independent-GPN |
| `ofml`, `sharedcell`, `dagnn_cat`, `shared` | OFML-Ens, Shared-DAG-Ens, DAGNN-Cat-Ens, Shared-Ens |
| `prestage` | the selection of the OFML-Ens setting before the evaluation runs (Appendix F) |
| `s04`, `p02`, `shallow`, `ens_v2` | OFML-Ens settings: the main text, p02, the shallow reference, the old setting |
| `xeon6130-v100`, `xeon6530-h100nvl` | two of the machines (2x Xeon Gold 6130 with 8x Tesla V100 SXM2; 2x Xeon Gold 6530 with 2x H100 NVL) |
| `dgx-spark-1`, `dgx-spark-2` | the two DGX Spark units on which the deep ensembles of Section 6.2 ran |

Comments in the code refer to design notes (`REPORTS/...`) that are not part of this repository. The Slurm scripts
record how the paper's runs were submitted on the authors' cluster; set `OFML_ROOT` to the repository root and `PY`
to the Python interpreter, and adapt the `#SBATCH` lines to your cluster.

## License

MIT (see [LICENSE](LICENSE)). The run records are distributed under the same terms. The dependencies are separate
projects under their own licenses. The Harano Aji fonts are not included.

## Citation

```bibtex
@article{ozaki2026ofml,
  title   = {Object-Flow Machine Learning: Operation-Level Surrogate Modeling for Self-Driving Laboratories},
  author  = {Ozaki, Yusuke and Kaizu, Kazunari and Takahashi, Koichi},
  journal = {arXiv preprint},
  year    = {2026}
}
```
