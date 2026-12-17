# Section 6.2: Transfer across protocols

This directory contains the code and run records of Section 6.2 of the paper and of its appendix. Six surrogate
models (OFML-GPN, Independent-GPN, OFML-Ens, Shared-DAG-Ens, DAGNN-Cat-Ens, Shared-Ens) learn from the 80 observations
of 10 source protocols, predict 7 target protocols without target observations (zero-shot), and are then adapted with
200 target observations selected by IVR. The external input of a protocol has one component per first-layer node
(1 for a serial protocol, 2 or 3 for a merge protocol). The true function of each operation type is drawn from a
Gaussian process; 40 true functions were drawn, and the 27 that met the exclusion criterion under neither GP surrogate
model enter the comparison. The internal name of this experiment is `p2`.

The experiment of the first arXiv version of the paper, in which all first-layer nodes of a protocol received the same
input, is at the git tag `arxiv-v1`.

![fig:exp-transfer](../docs/fig_transfer.png)

## Contents

```
transfer/
├── gpn/                              OFML-GPN and Independent-GPN (JAX, GPU)
│   ├── ofml_gpn/                     the GPN engine (see PROVENANCE.md)
│   ├── p1_common.py, p2_common.py    the benchmark: protocol terms, grid, input points of each protocol (Latin
│   │                                 hypercubes), true-function draws, noise, NRMSE, IVR
│   ├── p1_gpn_tools.py               posterior summaries (mean, covariance, PIT) on the target candidates
│   ├── bench/variants/               the inference method of Appendix E
│   │   ├── o36_source.py             entry point: source stage of OFML-GPN (tempering from the prior to the posterior of D_0)
│   │   ├── p2_slots_production.py    entry point: target stage (200 observations selected by IVR), both GP surrogate models
│   │   ├── o41_target.py             move of the target stage: trial sweeps and choice of the step size
│   │   ├── reduced_slots.py          particle system, weight update, resampling, pCN sweeps
│   │   ├── island_smc.py             particle populations ("islands") and the mixture prediction
│   │   └── ...                       modules imported by the two entry points
│   ├── slurm/p2_run.sbatch           job script of one run
│   ├── PROVENANCE.md                 origin of the code and of the run records
│   └── runs/                         benchmark files and run records (below)
├── ensembles/                        the four deep ensembles (PyTorch, CPU)
│   ├── p1_models.py, p2_models.py    OFML-Ens, Shared-DAG-Ens, DAGNN-Cat-Ens, Shared-Ens and the ensemble trainer
│   ├── p2_run.py                     one run of one ensemble
│   ├── p1_hpo.py, p1_run.py          hyperparameter search (Sobol, then GP + EI) on 4 tuning functions; the search used
│   │                                 the benchmark of the first arXiv version, and its selected settings are reused
│   ├── tests/                        checks of p2_models.py against p1_models.py and against a reference implementation
│   ├── bench_fit.py, configs/        timing benchmark of the trainer
│   ├── slurm/                        job scripts
│   └── runs/                         run records (below)
└── analysis/                         tables, figures and appendix values (all read the run records only)
    ├── p2_records.py                 readers of the run records; the exclusion criterion
    ├── make_p2_curves.py             NRMSE curves of the six surrogate models and the exclusion decisions
    ├── make_exp62.py                 fig:exp-transfer, tab:exp-transfer, tab:gpm-paired
    ├── p2_appendix_values.py         tab:gpm-exclusion, 95% coverage, run times and total computation
    ├── p2_input_distance.py          distance of the inputs of the target protocols from those of the source protocols
    └── plot_protocols.py             fig:exp-protocols
```

## Reproducing the tables and figures

All commands run in `transfer/analysis/` and read only the run records (CPU, seconds each).
`bash ../../scripts/reproduce_paper.sh` runs all of them and compares the `.tex` tables with the paper.

| Paper | Command | Run records |
|---|---|---|
| (input of the next two rows) | `python make_p2_curves.py` | `gpn/runs/p2_main/target`, `ensembles/runs/p2_main_ens` |
| fig:exp-transfer, tab:exp-transfer, tab:gpm-paired (the text of Section 6.2 quotes rows of tab:gpm-paired) | `python make_exp62.py` | `outputs/tables/p2_curves.npz` |
| inputs farther than the length-scale 0.5 from every source input (Section 6.2 and sec:gpm-bench) | `JAX_PLATFORMS=cpu python p2_input_distance.py` (rows `C1+C2` layer 3, `M` layers 2 and 3, `terminal`) | `gpn/runs/p2_main/problems` |
| tab:gpm-exclusion and the decision for each true function | `python p2_appendix_values.py` (writes `outputs/tables/p2_exclusion.csv`) | `gpn/runs/p2_main/target/*/rep_NN/rounds.jsonl` |
| 95% coverage (sec:gpm-diagnostics) | `python p2_appendix_values.py` | `gpn/runs/p2_main/target/*/rep_NN/predictions.npz` |
| run times and total computation of Section 6.2 (Appendix G) | `python p2_appendix_values.py` | `gpn/runs/p2_main/process_seconds.csv`, `ensembles/runs/p2_main_ens` |
| tab:gpm-hpo | values of `selected_<method>.json` | `ensembles/runs/hpo_2026-11-05_wide/` |
| fig:exp-protocols | `python plot_protocols.py --lang en` | none |

The `.tex` tables are written to `outputs/tables/`, the figures to `outputs/figures/`.

## Run records

| Directory | Contents |
|---|---|
| `gpn/runs/p2_design/design.json` | input points of each protocol (64 grid points for a serial protocol; Latin hypercubes of 8 points for the merge source protocols and of 128 points for the merge target protocols) |
| `gpn/runs/p2_main/problems/` | `rep_NN.npz`: true function NN (responses at the input points, source data D_0, noise of the target observations); `tune_NN.npz`: 4 further functions, not used |
| `gpn/runs/p2_main/source/ofml/rep_NN/` | source stage of OFML-GPN: `final.json` (configuration, status), `stages.jsonl` (tempering exponent and effective sample sizes of each stage), `predictions.npz` (prediction at t = 0) |
| `gpn/runs/p2_main/target/{ofml,indep}/rep_NN/` | target stage of OFML-GPN (`ofml`) and Independent-GPN (`indep`): `final.json` (configuration, status, NRMSE and coverage at every t), `rounds.jsonl` (one line per observation: chosen candidate, effective sample size of each population before resampling, resampled populations, step sizes, times), `predictions.npz` (mean, variance and PIT of the mixture prediction on the 640 candidates; OFML-GPN at every t, Independent-GPN for each particle system at the t at which it was updated) |
| `gpn/runs/p2_main/process_seconds.csv` | elapsed time of each process, used for Appendix G |
| `ensembles/runs/p2_main_ens/<method>/` | `rep_NN.json` (configuration, NRMSE(t), chosen candidates, times), `rep_NN.npz` (posterior mean and variance at every t) for `ofml` (OFML-Ens), `sharedcell` (Shared-DAG-Ens), `dagnn_cat` (DAGNN-Cat-Ens), `shared` (Shared-Ens) |
| `ensembles/runs/hpo_2026-11-05/`, `hpo_2026-11-05_wide/` | hyperparameter search (`<method>.jsonl`) and the selected settings (`selected_<method>.json`) |

In `rounds.jsonl` and `final.json`, `rules.harmonic` is the quantity ζ_t of the exclusion criterion of Appendix E
(harmonic mean over the populations of the effective sample size divided by the number of particles), and `B` is
the criterion ζ_t < 0.001. `rules.minimum` and `A` apply the same threshold to the minimum over the populations; the
paper does not use them. `gpn/PROVENANCE.md` describes how the records were produced and reduced.

## Running the experiment

One run of each model on true function NN (two digits):

```bash
cd transfer/gpn
sbatch --export=ALL,OFML_ROOT=<repository>,MODEL=ofml,REP=NN,OUT=<dir>  slurm/p2_run.sbatch   # OFML-GPN
sbatch --export=ALL,OFML_ROOT=<repository>,MODEL=indep,REP=NN,OUT=<dir> slurm/p2_run.sbatch   # Independent-GPN
cd ../ensembles
python p2_run.py --method ofml --design ../gpn/runs/p2_design/design.json \
    --problem ../gpn/runs/p2_main/problems/rep_NN.npz --compile 1 --threads 1 \
    --config runs/hpo_2026-11-05_wide/selected_ofml.json --out <dir>            # also sharedcell, dagnn_cat, shared
```

`slurm/p2_run.sbatch` contains the two Python commands of a GPN run and can be run with `bash` after setting the same
variables. OFML-GPN took a median of 2.4 hours per run and Independent-GPN 24.8 minutes on one H100 NVL; the ensembles
took a median of 8.1 to 97.4 minutes on one CPU thread of a DGX Spark.
