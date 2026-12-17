# transfer/gpn: provenance

## Code

`ofml_gpn/` is a copy of the authors' GPN engine (the package `gpn_smc` in `third_party/gpn_smc/`, which Section 6.3
uses) extended to protocols written as terms with merge operations (`graph_library.py`, `graph_backends.py`,
`term_library.py`) and to benchmarks whose protocols have their own lists of input points (`design_library.py`,
`design_backends.py`).

`bench/variants/` contains the inference method of Appendix E (Algorithm `alg:gpn`). The directory contains only the
modules that the two entry points of the paper's runs import:

| Entry point | Role |
|---|---|
| `python -m bench.variants.o36_source trial ...` | source stage of OFML-GPN: assimilation of the source data by tempering |
| `python -m bench.variants.p2_slots_production ...` | target stage of OFML-GPN and the whole run of Independent-GPN |

The file names keep the names used during development (see "Internal names" in `../README.md`).

## Run records

`runs/p2_main/` contains one record per surrogate model and true function (80 runs). All runs used the same settings
and seeds. Two revisions of the code produced them: 66 runs used the first revision, and 14 runs (OFML-GPN: true
functions 6, 9, 11, 20, 24, 28, 29, 30, 35, 39; Independent-GPN: 28, 30, 33, 39) used the second revision, which is
the one in this directory. The two revisions differ in `p2_slots_production.py`, `reduced_slots.py`, `o36_source.py`
and `o37_transfer.py` (`config.sources` of each `final.json` lists the SHA-256 of the files that produced the
record). We checked on true function 8 that the two revisions give the same records for both surrogate models (all
fields except the times, bit for bit).

The records are reduced copies of the original ones:

- `predictions.npz` keeps the arrays of the mixture over the 16 populations (`*_mean`, `*_variance`, `*_pit`) and
  omits the arrays per population (`*_island_mean`, `*_island_variance`, `*_island_pit`), which take about 2.4 GB.
  The kept arrays are bit for bit those of the original files. The `sha256` field of `final.json` refers to the
  original files.
- `source_endpoint.npz` (the particles at the end of the source stage, about 80 MB per true function) is omitted.
- The machine name is replaced by the device name `xeon6530-h100nvl`, and the Slurm job numbers are removed.
- `process_seconds.csv` gives the elapsed time of each process (source stage, target stage), including compilation,
  taken from the job logs. Appendix G uses these times.
