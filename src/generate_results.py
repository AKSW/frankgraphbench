#!/usr/bin/env python3
"""Automatically generate the benchmark results documentation page.

This script scans ``experiment_results/`` for result CSV files, merges them
per dataset, and renders ``docs/source/benchmark_results/results.md``.  The
page is derived *entirely* from the CSV files on disk -- there is no
hand-maintained table to keep in sync, so the docs can never drift from the
running data again.

Discovery, loading and rendering are fully automatic:

* every result CSV is classified as *metrics* or *execution-time* from its
  columns;
* the dataset "category" is recovered from the file name (run-variant
  suffixes are stripped, ``_enriched`` is kept as part of the identity);
* scratch/experimental runs (``test_*`` files) and the auxiliary ``metrics/``
  tree are skipped; everything else is rendered, so the report file name
  decides whether a run surfaces on the page;
* when the same model appears in more than one source the higher-precedence
  directory wins and the rest is *degraded to ignored*;
* ``kge_parameters/`` becomes the separate *Embedding Dimension Ablation*
  section.

Raw values are **never** altered -- the source CSVs are only read, never
written.  Only the on-page representation is rounded (``mean ± std``).

Run it directly or via ``make results``::

    python3 src/generate_results.py
"""
from __future__ import annotations

import csv
import re
from collections import OrderedDict
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------------------
# Locations (resolved from this file so the script is CWD-independent)
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "experiment_results"
CONFIG_DIR = ROOT / "config_files"
OUTPUT_PATH = ROOT / "docs" / "source" / "benchmark_results" / "results.md"

# ---------------------------------------------------------------------------
# Discovery / merge rules
# ---------------------------------------------------------------------------
# Scratch, experimental or auxiliary result trees that are not part of the
# public benchmark page.
SKIP_DIRS = {"metrics"}
# File-name prefixes marking scratch/experimental runs.
SKIP_PREFIXES = ("test_",)
# Ablation studies live in their own top-level section (not a dataset).
ABLATION_DIR = "kge_parameters"

# De-duplication precedence when the same model/result appears in more than
# one source (lower number wins).  ``fixed_db16_runs`` holds the canonical
# runs, so it takes precedence over the stale root-level ``@5`` files.
DIR_PRIORITY = {
    "fixed_db16_runs": 0,
    "mind": 1,
    "": 2,  # experiment_results/ root
    "gnns": 3,
    "e2rec_runs": 3,
    "colakg": 3,
}
DEFAULT_PRIORITY = 9

# File names are tokenised on ``_``.  These bare tokens denote the *file type*
# or a *run variant*; they are removed to recover the dataset identity.  The
# token order is not reliable across directories (e.g. root uses
# ``douban-movie_times_enriched.csv`` while ``fixed_db16_runs`` uses
# ``douban-movie_enriched_e2rec.csv``), so tokens are classified by identity
# rather than by position.
FILETYPE_TOKENS = frozenset({"times"})
RUN_VARIANT_TOKENS = frozenset({
    "gnns", "e2rec", "newtrans",
    "bPRMF", "cFKG", "cKE", "kGAT",
    "deep", "trans", "qwen",
})
# ``enriched`` is part of the dataset identity (its own section), not a run
# variant, but it is still a removable token when recovering the base slug.
ENRICHED_TOKEN = "enriched"

# ``<dataset>_<type>_embedding-<n>``  (ablation studies)
ABLATION_RE = re.compile(
    r"^(?P<dataset>.+)_"
    r"(?P<type>kge_enriched_embedding|kge_embedding|gnn_embedding)"
    r"-(?P<variant>\d+)$"
)

# Model-name prefixes used to detect GNN runs (for the shared GNN config ref).
GNN_MODEL_PREFIXES = ("BPRMF", "CFKG", "CKE", "KGAT", "Entity2Rec", "CoLaKG")

# Human-readable dataset names used in the templated prose.  Unknown datasets
# fall back to their slug.
DATASET_DISPLAY = {
    "ml-100k": "MovieLens-100k",
    "ml-1m": "MovieLens-1m",
    "lastfm": "LastFM",
    "douban-movie": "Douban Movie",
    "mind-small": "MIND-small",
    "yelp": "Yelp",
    "amazon-video_games-5": "Amazon Video Games",
}
# Section order for the main datasets; anything else is appended alphabetically.
PREFERRED_ORDER = (
    "ml-100k", "ml-1m", "lastfm", "douban-movie",
    "mind-small", "yelp", "amazon-video_games-5",
)
ENRICHED = "_enriched"

# Metric-name cleanups for display (CSV column stem -> page label).
METRIC_DISPLAY = {"F1.0-score": "F-score"}

# Overall-results intro paragraph (kept verbatim from the original page).
INTRO = (
    "Here we present the average and standard deviation results of the current "
    "benchmark version. We also point to the corresponding `.yml` configuration "
    "file used for each configuration so that users can consistently reproduce "
    "experiments or build new configurations based on one of them."
)


# ---------------------------------------------------------------------------
# Number formatting (reproduces the original page's `mean ± std` style)
# ---------------------------------------------------------------------------
def _fmt_metric(value: float) -> str:
    """Round a metric to 4 decimals and drop the leading zero (``.0993``)."""
    s = f"{value:.4f}"
    return s[1:] if s.startswith("0.") else s


def _fmt_time(value: float) -> str:
    """4 significant figures, keep trailing zeros, drop the leading zero."""
    s = np.format_float_positional(
        value, precision=4, unique=False, fractional=False, trim="k"
    )
    return s[1:] if s.startswith("0.") else s


def _metric_label(name: str) -> str:
    for src, dst in METRIC_DISPLAY.items():
        if name.startswith(src):
            return dst + name[len(src):]
    return name


def _mean_std(mean, std) -> str:
    try:
        mean_f = float(mean) if mean not in (None, "") else 0.0
    except (TypeError, ValueError):
        mean_f = 0.0
    try:
        std_f = float(std) if std not in (None, "") else 0.0
    except (TypeError, ValueError):
        std_f = 0.0
    return f"{_fmt_metric(mean_f)} ± {_fmt_metric(std_f)}"


def _time_mean_std(mean, std) -> str:
    try:
        mean_f = float(mean) if mean not in (None, "") else 0.0
    except (TypeError, ValueError):
        mean_f = 0.0
    try:
        std_f = float(std) if std not in (None, "") else 0.0
    except (TypeError, ValueError):
        std_f = 0.0
    return f"{_fmt_time(mean_f)} ± {_fmt_time(std_f)}"


# ---------------------------------------------------------------------------
# Discovery
# ---------------------------------------------------------------------------
def _read_rows(path: Path):
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _metric_names(rows) -> list:
    """Metric stems (column names before ``_mean``) in header order."""
    if not rows:
        return []
    names = []
    for col in rows[0].keys():
        if col == "model":
            continue
        if col.endswith("_mean"):
            names.append(col[: -len("_mean")])
    return names


def _classify(rows) -> str:
    names = _metric_names(rows)
    return "times" if names == ["execution_time"] else "metrics"


def parse_result_csv(path: Path):
    """Describe a result CSV, or return ``None`` if it must be skipped.

    The file name is tokenised on ``_`` and each token is classified by
    *identity* (file type / run variant / dataset part) rather than by
    position, because the token order is not consistent across directories.
    ``enriched`` is kept as part of the dataset identity (it gets its own
    section); ``times`` and the run-variant tokens are removed.
    """
    name = path.name
    if not name.endswith(".csv"):
        return None
    stem = name[: -len(".csv")]
    rel = path.relative_to(RESULTS_DIR)
    rel_dir = rel.parent.as_posix()  # "" for files in the root

    if rel_dir in SKIP_DIRS:
        return None
    if stem.startswith(SKIP_PREFIXES):
        return None

    is_times = stem.endswith("_times")

    # Ablation studies: <dataset>_<type>_embedding-<n>[_times]
    ablation_stem = stem[: -len("_times")] if is_times else stem
    ablation = ABLATION_RE.match(ablation_stem)
    if ablation:
        return {
            "kind": "ablation",
            "dataset": ablation.group("dataset"),
            "ablation_type": ablation.group("type"),
            "variant": int(ablation.group("variant")),
            "run_variant": None,
            "is_times": is_times,
            "rel_dir": rel_dir,
            "path": path,
            "root_rel": path.relative_to(ROOT).as_posix(),
        }

    # Dataset: classify tokens by identity.
    run_variant = None
    identity = []
    for tok in stem.split("_"):
        if tok in FILETYPE_TOKENS:
            continue  # "times" -> file type, not part of the identity
        if tok == ENRICHED_TOKEN:
            identity.append(tok)  # keep: part of the dataset identity
        elif tok in RUN_VARIANT_TOKENS:
            if run_variant is None:
                run_variant = "_" + tok
            # dropped from the identity
        else:
            identity.append(tok)

    dataset = "_".join(identity)
    if not dataset:
        return None

    return {
        "kind": "dataset",
        "dataset": dataset,
        "ablation_type": None,
        "variant": None,
        "run_variant": run_variant,
        "is_times": is_times,
        "rel_dir": rel_dir,
        "path": path,
        "root_rel": path.relative_to(ROOT).as_posix(),
    }


def discover() -> list:
    """Read every result CSV and attach its classification + rows."""
    entries = []
    for path in sorted(RESULTS_DIR.rglob("*.csv")):
        info = parse_result_csv(path)
        if info is None:
            continue
        rows = _read_rows(path)
        info["rows"] = rows
        info["csv_kind"] = _classify(rows)
        info["metrics"] = _metric_names(rows)
        entries.append(info)
    return entries


# ---------------------------------------------------------------------------
# Merging (values preserved; only display formatting is applied later)
# ---------------------------------------------------------------------------
def _priority(entry) -> tuple:
    return (DIR_PRIORITY.get(entry["rel_dir"], DEFAULT_PRIORITY), entry["path"].name)


def merge_metrics(metric_entries: list):
    """Merge metrics CSVs for one dataset.

    Picks the schema of the highest-precedence file as primary, merges every
    file sharing that schema (first model wins), and *degrades to ignoring*
    files whose schema is incompatible (e.g. stale ``@5`` vs current ``@10``).
    """
    if not metric_entries:
        return None
    metric_entries = sorted(metric_entries, key=_priority)
    primary = tuple(metric_entries[0]["metrics"])

    merged = OrderedDict()   # model -> list[(mean, std)] in schema order
    sources = []
    for e in metric_entries:
        if tuple(e["metrics"]) != primary:
            continue  # incompatible schema -> degrade to ignore
        sources.append(e)
        for row in e["rows"]:
            model = row.get("model")
            if model is None or model in merged:
                continue  # higher-precedence file already provided it
            merged[model] = [
                (row.get(f"{m}_mean"), row.get(f"{m}_std")) for m in primary
            ]
    if not merged:
        return None
    return {"schema": primary, "rows": merged, "sources": sources}


def _split_host(model_raw: str):
    """Split ``"<model> (CPU: ...; RAM: ...; GPUs: [...])"`` into its parts."""
    marker = " (CPU:"
    idx = model_raw.rfind(marker)
    if idx == -1:
        return model_raw, "unspecified host"
    base = model_raw[:idx]
    host = model_raw[idx + 1:]  # "(CPU: ...)"
    if host.startswith("(") and host.endswith(")"):
        host = host[1:-1]
    return base, host


def merge_times(time_entries: list, active_dirs=None):
    """Merge execution-time CSVs, grouped by host machine.

    ``active_dirs`` (a set of directory keys, or ``None`` to accept every
    source) restricts the merge to the directories whose *metrics* survived the
    schema-compatibility filter.  This keeps the execution-time tables
    consistent with the results tables: a stale/incompatible source (e.g. the
    ``@5`` ``e2rec_runs/`` or root files) is degraded-to-ignored for times too,
    instead of injecting models that have no results-table counterpart.

    Returns ``(hosts, host_sources)`` where ``hosts`` maps a host label to an
    ``OrderedDict`` of model -> (mean, std) and ``host_sources`` maps the host
    label to the list of contributing CSV entries.
    """
    hosts = OrderedDict()
    host_sources = {}
    if not time_entries:
        return hosts, host_sources
    for e in sorted(time_entries, key=_priority):
        if active_dirs is not None and e["rel_dir"] not in active_dirs:
            continue  # source not active for this dataset's metrics -> ignore
        for row in e["rows"]:
            model_raw = row.get("model")
            if model_raw is None:
                continue
            base, host = _split_host(model_raw)
            if host not in hosts:
                hosts[host] = OrderedDict()
                host_sources[host] = []
            if base in hosts[host]:
                continue  # higher-precedence file already provided it
            hosts[host][base] = (
                row.get("execution_time_mean"),
                row.get("execution_time_std"),
            )
            if e not in host_sources[host]:
                host_sources[host].append(e)
    return hosts, host_sources


# ---------------------------------------------------------------------------
# Reference helpers
# ---------------------------------------------------------------------------
def _join_refs(refs) -> str:
    refs = list(refs)
    if not refs:
        return ""
    if len(refs) == 1:
        return refs[0]
    return ", ".join(refs[:-1]) + " and " + refs[-1]


def _ref(entry) -> str:
    return f"`{entry['root_rel']}`"


def discover_configs(slug: str, used_gnns: bool) -> list:
    """Auto-discover the config file(s) for a dataset (current, non-stale).

    References the exact ``run_<slug>.yml``; for ``_enriched`` slugs without an
    exact match it falls back to the base dataset config.  When GNN runs are
    present it also references the dataset-specific GNN config if one exists,
    otherwise the shared ``run_gnns.yml``.  Only files that actually exist are
    referenced, so no link is ever broken.
    """
    refs = []

    def add(path: Path):
        r = path.relative_to(ROOT).as_posix()
        if r not in refs:
            refs.append(r)

    exact = sorted(CONFIG_DIR.rglob(f"run_{slug}.yml"))
    if exact:
        for p in exact:
            add(p)
    elif slug.endswith(ENRICHED):
        base = slug[: -len(ENRICHED)]
        for p in sorted(CONFIG_DIR.rglob(f"run_{base}.yml")):
            add(p)

    if used_gnns:
        specific = sorted(
            list(CONFIG_DIR.rglob(f"run_gnns_{slug}.yml"))
            + list(CONFIG_DIR.rglob(f"run_{slug}_gnns.yml"))
        )
        if specific:
            for p in specific:
                add(p)
        else:
            shared = sorted(CONFIG_DIR.rglob("run_gnns.yml"))
            for p in shared:
                add(p)
    return refs


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------
def _render_table(header: list, rows: "OrderedDict[str, list]") -> list:
    lines = ["| " + " | ".join(header) + " |"]
    lines.append("|" + "|".join(["---"] * len(header)) + "|")
    for model, cells in rows.items():
        safe_model = model.replace("|", "\\|")
        lines.append("|" + "|".join([safe_model] + cells) + "|")
    return lines


def _dataset_sections(entries: list) -> list:
    by_dataset = {}
    for e in entries:
        if e["kind"] != "dataset":
            continue
        bucket = by_dataset.setdefault(e["dataset"], {"metrics": [], "times": []})
        bucket["metrics" if e["csv_kind"] == "metrics" else "times"].append(e)

    # Order: preferred bases (each followed by its _enriched variant), then the
    # rest alphabetically -- fully automatic, deterministic.
    order, seen = [], set()
    for base in PREFERRED_ORDER:
        for slug in (base, base + ENRICHED):
            if slug in by_dataset and slug not in seen:
                order.append(slug)
                seen.add(slug)
    for slug in sorted(by_dataset):
        if slug not in seen:
            order.append(slug)
            seen.add(slug)

    lines = []
    for slug in order:
        data = by_dataset[slug]
        base_slug = slug[: -len(ENRICHED)] if slug.endswith(ENRICHED) else slug
        display = DATASET_DISPLAY.get(base_slug, base_slug)
        enriched_clause = " with DBpedia enrichment" if slug.endswith(ENRICHED) else ""

        metrics = merge_metrics(data["metrics"])

        # Keep the execution-time tables consistent with the results tables:
        # only merge times from directories whose metrics survived the
        # schema-compatibility filter (plus any times-only directory).  A
        # stale/incompatible source (e.g. the ``@5`` ``e2rec_runs/`` or root
        # files) is degraded-to-ignored for times as well.
        if metrics is not None:
            active_dirs = {e["rel_dir"] for e in metrics["sources"]}
            metrics_dirs = {e["rel_dir"] for e in data["metrics"]}
            times_dirs = {e["rel_dir"] for e in data["times"]}
            active_dirs |= times_dirs - metrics_dirs
        else:
            active_dirs = None  # no results table -> accept every time source
        hosts, host_sources = merge_times(data["times"], active_dirs)

        used_gnns = any(
            e["run_variant"] == "_gnns"
            or any(m.startswith(GNN_MODEL_PREFIXES) for m in _model_names(e))
            for e in data["metrics"] + data["times"]
        )
        config_refs = discover_configs(slug, used_gnns)

        lines.append(f"## {slug}")
        lines.append("")

        intro = (
            f"Experiment ran using the {display} dataset{enriched_clause} with "
            f"the following presented models and their configurations."
        )
        if config_refs:
            intro += (
                " The complete configuration can be found in "
                + _join_refs([f"`{r}`" for r in config_refs])
            )
        lines.append(intro + ":")
        lines.append("")

        if metrics:
            lines.append(
                "- Summarized results from "
                + _join_refs([_ref(e) for e in metrics["sources"]])
                + ":"
            )
            lines.append("")
            header = ["Model"] + [_metric_label(m) for m in metrics["schema"]]
            rendered = OrderedDict(
                (model, [_mean_std(mn, sd) for (mn, sd) in pairs])
                for model, pairs in metrics["rows"].items()
            )
            lines.extend(_render_table(header, rendered))
            lines.append("")

        for host, models in hosts.items():
            lines.append(
                "- Summarized execution time results from "
                + _join_refs([_ref(e) for e in host_sources[host]])
                + f" (configuration: {host}):"
            )
            lines.append("")
            rendered = OrderedDict(
                (model, [_time_mean_std(mn, sd)]) for model, (mn, sd) in models.items()
            )
            lines.extend(_render_table(["Model", "Execution Time (s)"], rendered))
            lines.append("")

    return lines


def _model_names(entry) -> list:
    return [r.get("model", "") for r in entry["rows"]]


def _ablation_section(entries: list) -> list:
    abl = [
        e for e in entries
        if e["kind"] == "ablation" and e["csv_kind"] == "metrics"
    ]
    if not abl:
        return []

    groups = OrderedDict()
    for e in abl:
        groups.setdefault((e["dataset"], e["ablation_type"]), []).append(e)

    lines = ["# Embedding Dimension Ablation", ""]
    for (dataset, atype), files in groups.items():
        files.sort(key=lambda e: e["variant"])
        display = DATASET_DISPLAY.get(dataset, dataset)
        lines.append(f"## {dataset} {atype}")
        lines.append("")
        for e in files:
            config = sorted(CONFIG_DIR.rglob(f"{atype}-{e['variant']}.yml"))
            config_ref = (
                f"`{config[0].relative_to(ROOT).as_posix()}`" if config else ""
            )
            prose = (
                f"Ablation experiment changing the embedding dimension "
                f"(`{atype}`) on the {display} dataset."
            )
            if config_ref:
                prose += f" The complete configuration can be found in {config_ref}"
            prose += (
                f", and the full results besides averages and standard "
                f"deviations can be found in `{e['root_rel']}`:"
            )
            lines.append(prose)
            lines.append("")

            schema = tuple(e["metrics"])
            rendered = OrderedDict(
                (
                    r.get("model", ""),
                    [_mean_std(r.get(f"{m}_mean"), r.get(f"{m}_std")) for m in schema],
                )
                for r in e["rows"]
            )
            header = ["Model"] + [_metric_label(m) for m in schema]
            lines.extend(_render_table(header, rendered))
            lines.append("")
    return lines


def build_page(entries: list) -> str:
    lines = ["# Overall Results", INTRO, ""]
    lines.extend(_dataset_sections(entries))
    lines.extend(_ablation_section(entries))
    # Collapse accidental trailing blank lines, end with a single newline.
    text = "\n".join(lines).rstrip() + "\n"
    # Tidy: ensure exactly one blank line between sections (no triple gaps).
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text


def main() -> None:
    entries = discover()
    page = build_page(entries)
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(page, encoding="utf-8")
    n_datasets = len({e["dataset"] for e in entries if e["kind"] == "dataset"})
    n_ablations = len(
        {(e["dataset"], e["ablation_type"]) for e in entries if e["kind"] == "ablation"}
    )
    print(f"Wrote {OUTPUT_PATH.relative_to(ROOT)}")
    print(f"  datasets: {n_datasets}, ablation groups: {n_ablations}, "
          f"source CSVs: {len(entries)}")


if __name__ == "__main__":
    main()