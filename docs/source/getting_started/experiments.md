# Running experiments: datasets, configurations and results

This page explains **where the inputs go** (raw datasets and experiment
configuration files) and **how results are named and surfaced** with
`make results`.

There are three locations to know about:

| What | Where |
|---|---|
| Raw datasets | `datasets/<dataset-name>/` |
| Converted datasets | `datasets/<dataset-name>/processed/` (written by `data_integration`) |
| Experiment configurations | `config_files/` (one `.yml` file per experiment) |
| Experiment results | `experiment_results/` — paths set by each config's `report` directive |

## 1. Datasets: `datasets/`

Raw downloads live in `datasets/<dataset-name>/`:

- **Standard datasets** (MovieLens, LastFM, Yelp, ...) are downloaded with
  the bash scripts in `datasets/`, e.g. `cd datasets && bash ml-100k.sh`.
- **Citation datasets** (`acl`, `arxiv`, `peerread`, `refseer`) have no
  download script: place their two raw files directly in
  `datasets/<dataset-name>/` — `papers.json` (paper metadata) and
  `contexts.json` (citation contexts).

Convert the raw files into the standardized FranK format with
`data_integration`:

```shell
data_integration -d 'acl' -i 'datasets/acl' -o 'datasets/acl/processed' \
    -ci -cu -cr
```

or, equivalently, with the matching [Makefile](https://github.com/AKSW/frankgraphbench/blob/main/Makefile)
target (e.g. `make acl`). This writes `item.csv`, `user.csv` and `rating.csv`
into `datasets/<dataset-name>/processed/`, which is what the experiment
configuration files point at. See the [quick start](./quick_start.md) for the
full list of `data_integration` arguments.

## 2. Experiments: `config_files/`

Each experiment is a single YAML file under `config_files/`, organized by
dataset family:

| Experiment family | Config directory |
|---|---|
| MovieLens | `config_files/movielens/` |
| LastFM | `config_files/lastfm/` |
| Douban Movie | `config_files/douban/` |
| MIND-small | `config_files/mind-small/` |
| Yelp | `config_files/yelp/` |
| Amazon Video Games | `config_files/amazon/` |
| CHEMBL (leishmania, trypanosoma) | `config_files/chembl/` |
| Citation datasets (acl, arxiv, peerread, refseer) | `config_files/citation/` |
| GNN models | `config_files/gnns/` |
| KGE models and ablations | `config_files/kge/`, `config_files/kge_parameters/` |

The config file is the single input that defines the whole pipeline: the
dataset paths (pointing at `datasets/<dataset-name>/processed/`), the
pre-processing methods, the splitting method, the models to evaluate, the
evaluation metrics, and **where the results are written** (the `report`
directive). See the [config reference](./config.md) for the full description
of every directive.

Run an experiment with the framework CLI, or with the matching `make` target:

```shell
framework -c 'config_files/citation/test_acl_walk.yml'
```

## 3. Results: `experiment_results/`

The result paths are set inside the config file's `report` directive:

```yaml
experiment:
  # ...
  report:
    file: "experiment_results/acl/acl.csv"
    execution_times:
      file: "experiment_results/acl/acl_times.csv"
```

- `report.file` (mandatory) — the CSV with the metric results (per-fold
  values plus the mean and standard deviation of each metric);
- `report.execution_times.file` (optional) — the CSV with the per-fold
  execution times, written only when this sub-directive is present.

By convention, the results of a dataset go in a sub-directory named after the
dataset. **The file name decides whether and how the run is surfaced on the
benchmark page** — see the next section.

## 4. Naming result files and surfacing them with `make results`

`make results` runs `src/generate_results.py`, which scans every `*.csv`
under `experiment_results/` and regenerates
`docs/source/benchmark_results/results.md` — the
[Benchmark Results](../benchmark_results/results.md) page. There is no
hand-maintained table: the page is derived entirely from the CSVs on disk, so
the file *name* you choose in `report.file` is what controls the outcome.

### Which files are rendered

- CSVs whose file name starts with `test_` are considered scratch/experimental
  runs and are **never** rendered (this is how the `test_*_walk.csv` citation
  and CHEMBL runs stay off the public page).
- CSVs under `experiment_results/metrics/` are auxiliary and are **never**
  rendered.
- Every other CSV under `experiment_results/` is rendered: files whose name
  ends in `_times` become execution-time tables, all others become metrics
  tables.

### How the file name becomes a section

The file name (minus `.csv`) is tokenised on `_` to recover the dataset
identity:

- the token `times` only marks the file type;
- the run-variant tokens `gnns`, `e2rec`, `newtrans`, `bPRMF`, `cFKG`, `cKE`,
  `kGAT`, `deep`, `trans` and `qwen` are stripped from the identity;
- `enriched` is **kept** as part of the dataset identity (it gets its own
  section);
- the remaining tokens form the dataset slug, which becomes the page section
  (unknown slugs are displayed as-is; known ones use their friendly name,
  e.g. `ml-100k` → "MovieLens-100k").

Examples:

| `report.file` | Section on the page |
|---|---|
| `experiment_results/acl/acl.csv` | `acl` (metrics) |
| `experiment_results/acl/acl_times.csv` | `acl` (execution times) |
| `experiment_results/ml-100k_enriched.csv` | `ml-100k_enriched` |
| `experiment_results/acl/acl_walk.csv` | `acl_walk` — `walk` is not a known run-variant token, so it stays part of the name |
| `experiment_results/acl/test_acl_walk.csv` | *not rendered* (`test_` prefix) |

Note that files matching `<dataset>_<type>_embedding-<n>` (with `type` one of
`kge_embedding`, `kge_enriched_embedding`, `gnn_embedding`) are rendered as
the separate *Embedding Dimension Ablation* section instead.

### Surfacing a run

1. Point `report.file` (and optionally `report.execution_times.file`) in your
   config at a CSV whose name does **not** start with `test_` and is not
   inside `experiment_results/metrics/` — e.g.
   `experiment_results/<dataset>/<dataset>.csv`.
2. Run the experiment (`framework -c ...` or the matching `make` target).
3. Run `make results` from the repository root to regenerate the benchmark
   page, and commit the regenerated
   `docs/source/benchmark_results/results.md`.

If the same model appears in more than one source CSV, the file in the
highest-precedence directory wins (`fixed_db16_runs` first, then `mind`, the
`experiment_results/` root, then `gnns`/`e2rec_runs`/`colakg`); the others are
ignored for that model. Raw values are never altered by the generator — only
the on-page representation is rounded.

## Example: citation experiments

The citation datasets (`acl`, `arxiv`, `peerread`, `refseer`) follow the same
flow; their configs and results are summarized here as a worked example:

| Dataset | Config file | Run (`make`) | Current results |
|---|---|---|---|
| acl | `config_files/citation/test_acl_walk.yml` | `make experiment-citation-acl` | `experiment_results/acl/test_acl_walk.csv` |
| arxiv | `config_files/citation/test_arxiv_walk.yml` | `make experiment-citation-arxiv` | `experiment_results/arxiv/test_arxiv_walk.csv` |
| peerread | `config_files/citation/test_peerread_walk.yml` | `make experiment-citation-peerread` | `experiment_results/peerread/test_peerread_walk.csv` |
| refseer | `config_files/citation/test_refseer_walk.yml` | `make experiment-citation-refseer` | `experiment_results/refseer/test_refseer_walk.csv` |

All four run the same pipeline shape: a `filter_kcore` pre-processing step
(`k: 5`), a 5-fold user-level split, the `deepwalk_based` model, and
F-score/recall/precision/MAP/nDCG@25. Because their report files start with
`test_`, they are currently scratch runs and do not appear on the benchmark
page; renaming the `report.file` entries as described above surfaces them.

## Next steps

- [Setting up the configuration file](./config.md) — full reference of every
  config directive.
- [Supported datasets, models and metrics](./support.md) — what is available
  out of the box.
- [Adding a new dataset](../contributing/add_dataset.md) — if your dataset is
  not supported yet.
- The chart generation module (see the
  [README](https://github.com/AKSW/frankgraphbench#chart-generation)) can
  turn result CSVs from `experiment_results/` into CD-Diagrams.