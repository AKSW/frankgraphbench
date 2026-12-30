"""Disk cache of experiment results, enabling interrupted runs to resume.

When the experiment's ``report`` block configures an ``execution_cache``
file::

    report:
      file: "experiment_results/citation/peerread_kge.csv"
      execution_times:
        file: "experiment_results/citation/peerread_kge_times.csv"
      execution_cache:
        file: "caches/citation/peerread_kge.json"

every completed (model, fold) result -- the metric values and the execution
time -- is persisted to that JSON file right after it is produced. Re-running
the same configuration reuses the stored results instead of retraining, so an
experiment interrupted by a crash or a manual stop continues from where it
stopped rather than redoing finished work.

The cache is validated on load and regenerated whenever it cannot be trusted:

* a missing or unreadable file starts a fresh run;
* a file produced under a different configuration -- i.e. whose
  :func:`run_fingerprint` (dataset + preprocess + split + evaluation) differs
  from the current one -- is ignored with a warning;
* a file stamped with a different cache format version is ignored;
* each entry stores the metric names it was computed with and is skipped when
  they no longer match.

Entries are keyed by a :func:`model_fingerprint` of the model's configuration
entry (``name`` + ``config`` + ``parameters``), *not* by ``model.name()``:
the display name omits parameters such as ``seed``, ``n_walks`` and ``epochs``
for some models and cannot safely identify a configuration. Writes are atomic
(temporary file + ``os.replace``), so a crash mid-write cannot corrupt the
cache: the last fully written state survives.
"""
from __future__ import annotations

import hashlib
import json
import os
import typing as t

from .reporter.report import get_host_info

# Bumped whenever the on-disk schema changes; a cache file stamped with a
# different version is regenerated.
CACHE_VERSION = 1


def _canonical_hash(payload: t.Any) -> str:
    """Stable SHA-256 of a JSON-serializable object (key order irrelevant)."""
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def run_fingerprint(experiment: dict) -> str:
    """Fingerprint of everything in the experiment that affects the results.

    Covers the dataset, the preprocessing methods, the split and the evaluation
    configuration -- plus the cache format version. The ``models`` list is
    deliberately excluded (each model entry carries its own
    :func:`model_fingerprint`, so adding or removing a model does not
    invalidate the other models' cached results) and so is ``report`` (whose
    file paths do not affect the results).
    """
    payload = {
        "version": CACHE_VERSION,
        "dataset": experiment.get("dataset"),
        "preprocess": experiment.get("preprocess"),
        "split": experiment.get("split"),
        "evaluation": experiment.get("evaluation"),
    }
    return _canonical_hash(payload)


def model_fingerprint(model_config: dict) -> str:
    """Fingerprint of a single ``models:`` entry (name + config + parameters).

    Content-based, so the same configuration always maps to the same key even
    if the ``models:`` list is reordered or extended, and two entries that
    differ in any parameter get different keys.
    """
    return _canonical_hash(model_config)


class ExecutionCache:
    """Persists the (model, fold) results of one experiment to a JSON file.

    The file has the shape::

        {
          "version": 1,
          "run_fingerprint": "<sha256 of the result-affecting config>",
          "entries": {
            "<model fingerprint>": {
              "model_name": "<display name of the model>",
              "folds": {
                "1": {
                  "metric_names": ["MAP", "nDCG"],
                  "metric_vals": [0.12, 0.34],
                  "execution_time": 123.4,
                  "host": {"cpu": "...", "ram_gb": 32, "gpus": [], "hostname": "..."}
                }
              }
            }
          }
        }

    Fold indices are 1-based, matching the ``fold-1_...`` report columns and
    the fold index the dataloader attaches to each disturbed graph.
    """

    def __init__(self, path: str, run_fingerprint: str):
        self.path = path
        self._run_fingerprint = run_fingerprint
        # The host that produced the cached entries, for provenance. Sampled
        # once per run rather than per entry (it queries the GPU drivers).
        self._host = get_host_info()
        self._entries: dict = {}
        self._load()

    def _load(self) -> None:
        """Load the cache file, keeping only what matches this configuration.

        A missing, unreadable, version-mismatched or configuration-mismatched
        file leaves the cache empty (a fresh run); the old file is overwritten
        on the first write, so a stale cache can never be served.
        """
        if not os.path.exists(self.path):
            return
        try:
            with open(self.path, "r", encoding="utf-8") as f:
                data = json.load(f)
        except (json.JSONDecodeError, OSError) as e:
            print(f"Warning: could not read execution cache '{self.path}': {e}. Starting fresh.")
            return
        if not isinstance(data, dict):
            print(f"Warning: execution cache '{self.path}' is not a JSON object. Starting fresh.")
            return
        if data.get("version") != CACHE_VERSION:
            print(f"Execution cache '{self.path}' has format version "
                  f"{data.get('version')!r} (expected {CACHE_VERSION}). Starting fresh.")
            return
        if data.get("run_fingerprint") != self._run_fingerprint:
            print(f"Execution cache '{self.path}' was produced under a different "
                  f"configuration. Starting fresh.")
            return
        entries = data.get("entries")
        if isinstance(entries, dict):
            self._entries = entries

    def get(self, model_fp: str, fold: int,
            metric_names: t.Optional[list] = None) -> t.Optional[t.Tuple[list, float]]:
        """Return ``(metric_vals, execution_time)`` for a completed pair.

        Returns ``None`` -- a cache miss to be recomputed -- when the pair was
        never run, when the stored entry is malformed, or when the stored
        metric names no longer match ``metric_names`` (a defensive guard: the
        run fingerprint already covers the evaluation configuration).
        """
        entry_holder = self._entries.get(model_fp)
        if not isinstance(entry_holder, dict):
            return None
        folds = entry_holder.get("folds")
        if not isinstance(folds, dict):
            return None
        entry = folds.get(str(fold))
        if not isinstance(entry, dict):
            return None
        if metric_names is not None and entry.get("metric_names") != list(metric_names):
            print(f"Warning: cached metrics do not match the current evaluation "
                  f"({entry.get('metric_names')} != {list(metric_names)}); "
                  f"recomputing fold {fold}.")
            return None
        metric_vals = entry.get("metric_vals")
        execution_time = entry.get("execution_time")
        if not isinstance(metric_vals, list) or not isinstance(execution_time, (int, float)):
            return None
        return metric_vals, execution_time

    def put(self, model_fp: str, fold: int, model_name: str,
            metric_names: list, metric_vals: list,
            execution_time: float) -> None:
        """Store one completed (model, fold) result and persist the cache.

        The write is atomic (temporary file + ``os.replace``), so an
        interruption mid-write leaves the previous valid state in place.
        """
        entry = self._entries.setdefault(model_fp, {"model_name": model_name, "folds": {}})
        entry["model_name"] = model_name
        entry["folds"][str(fold)] = {
            "metric_names": list(metric_names),
            "metric_vals": list(metric_vals),
            "execution_time": execution_time,
            "host": self._host,
        }
        self._save()

    def _save(self) -> None:
        """Atomically rewrite the whole cache file."""
        data = {
            "version": CACHE_VERSION,
            "run_fingerprint": self._run_fingerprint,
            "entries": self._entries,
        }
        folder = os.path.dirname(self.path)
        if folder:
            os.makedirs(folder, exist_ok=True)
        tmp_path = self.path + ".tmp"
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
        os.replace(tmp_path, self.path)