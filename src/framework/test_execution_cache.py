"""Checks for the experiment execution cache.

Run with::

    python3 -m framework.test_execution_cache

from the repository root, or directly -- the file bootstraps ``sys.path``
when executed as a plain script.

The checks below cover the fingerprint functions (stability and sensitivity),
the save/load round-trip of an ``ExecutionCache``, every invalidation rule
(missing file, corrupt file, version mismatch, run-configuration mismatch,
metric-name mismatch), the atomicity of the writes, and -- end to end -- a
simulated experiment that is interrupted mid-way and resumed from the cache,
asserting that the resumed run produces exactly the results of an
uninterrupted one and recomputes only the pairs that were never completed.
"""

import json
import sys
import tempfile
from pathlib import Path

if __package__ in (None, ""):
    # Executed as a plain script: put ``src`` on the path so the package
    # imports without an editable install.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from framework.execution_cache import (
    CACHE_VERSION,
    ExecutionCache,
    model_fingerprint,
    run_fingerprint,
)


def _experiment(**overrides) -> dict:
    """A minimal experiment config; ``overrides`` replaces top-level keys."""
    experiment = {
        "dataset": {"name": "ml-100k"},
        "preprocess": [{"method": "filter_kcore", "parameters": {"k": 20}}],
        "split": {"seed": 42, "test": {"method": "k_fold", "k": 5, "level": "user"}},
        "models": [
            {"name": "deepwalk_based", "config": {"save_weights": True},
             "parameters": {"walk_len": 10, "seed": 42}},
        ],
        "evaluation": {"k": 10, "relevance_threshold": 0, "metrics": ["MAP", "nDCG"]},
        "report": {"file": "experiment_results/x.csv"},
    }
    experiment.update(overrides)
    return experiment


def _model(**overrides) -> dict:
    model = {"name": "transE", "config": {"save_weights": True},
             "parameters": {"embedding_dim": 150, "epochs": 25, "seed": 42}}
    model.update(overrides)
    return model


def test_run_fingerprint() -> None:
    base = run_fingerprint(_experiment())
    # Stable for the same configuration.
    assert run_fingerprint(_experiment()) == base
    # Key order inside the config must not matter (canonical JSON).
    reordered = _experiment()
    reordered["split"] = {"test": {"level": "user", "k": 5, "method": "k_fold"}, "seed": 42}
    assert run_fingerprint(reordered) == base
    # Sensitive to everything that affects the results.
    assert run_fingerprint(_experiment(dataset={"name": "ml-1m"})) != base
    assert run_fingerprint(_experiment(preprocess=[])) != base
    assert run_fingerprint(_experiment(
        split={"seed": 43, "test": {"method": "k_fold", "k": 5, "level": "user"}})) != base
    assert run_fingerprint(_experiment(
        evaluation={"k": 5, "relevance_threshold": 0, "metrics": ["MAP", "nDCG"]})) != base
    # Insensitive to the parts that do not affect the results: the report
    # paths, and the models list (each model carries its own fingerprint).
    assert run_fingerprint(_experiment(report={"file": "other.csv"})) == base
    assert run_fingerprint(_experiment(models=[])) == base
    assert run_fingerprint(_experiment(models=_experiment()["models"] + [_model()])) == base


def test_model_fingerprint() -> None:
    base = model_fingerprint(_model())
    assert model_fingerprint(_model()) == base
    # Key order must not matter.
    assert model_fingerprint({"parameters": {"seed": 42, "embedding_dim": 150, "epochs": 25},
                              "config": {"save_weights": True}, "name": "transE"}) == base
    # Any parameter change yields a different key.
    assert model_fingerprint(_model(parameters={"embedding_dim": 100, "epochs": 25, "seed": 42})) != base
    assert model_fingerprint(_model(name="transH")) != base
    assert model_fingerprint(_model(config={})) != base


def test_round_trip() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        path = str(Path(tmp) / "sub" / "cache.json")
        cache = ExecutionCache(path, run_fingerprint(_experiment()))
        assert cache.get(model_fingerprint(_model()), 1) is None  # fresh: miss
        cache.put(model_fingerprint(_model()), 1, "TransE based model",
                  ["MAP", "nDCG"], [0.12, 0.34], 123.4)
        assert not Path(path + ".tmp").exists()  # atomic write leaves no temp
        # A second instance over the same file reuses the stored result.
        reopened = ExecutionCache(path, run_fingerprint(_experiment()))
        assert reopened.get(model_fingerprint(_model()), 1, ["MAP", "nDCG"]) == ([0.12, 0.34], 123.4)
        # The file holds the documented schema.
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        assert data["version"] == CACHE_VERSION
        assert data["run_fingerprint"] == run_fingerprint(_experiment())
        entry = data["entries"][model_fingerprint(_model())]
        assert entry["model_name"] == "TransE based model"
        assert entry["folds"]["1"]["metric_vals"] == [0.12, 0.34]
        assert entry["folds"]["1"]["execution_time"] == 123.4
        assert "host" in entry["folds"]["1"]


def test_isolation() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        path = str(Path(tmp) / "cache.json")
        cache = ExecutionCache(path, run_fingerprint(_experiment()))
        model_a, model_b = _model(), _model(parameters={"embedding_dim": 100})
        cache.put(model_fingerprint(model_a), 1, "A", ["MAP"], [0.5], 10.0)
        # Other folds and other models are misses.
        assert cache.get(model_fingerprint(model_a), 2) is None
        assert cache.get(model_fingerprint(model_b), 1) is None
        # Storing the second fold of model A keeps the first.
        cache.put(model_fingerprint(model_a), 2, "A", ["MAP"], [0.6], 20.0)
        assert cache.get(model_fingerprint(model_a), 1) == ([0.5], 10.0)
        assert cache.get(model_fingerprint(model_a), 2) == ([0.6], 20.0)


def test_invalidations() -> None:
    experiment = _experiment()
    fingerprint = run_fingerprint(experiment)
    model_fp = model_fingerprint(_model())
    with tempfile.TemporaryDirectory() as tmp:
        path = str(Path(tmp) / "cache.json")
        cache = ExecutionCache(path, fingerprint)
        cache.put(model_fp, 1, "TransE based model", ["MAP"], [0.5], 10.0)

        # A different run configuration starts fresh (and overwrites on write).
        other = ExecutionCache(path, run_fingerprint(_experiment(dataset={"name": "ml-1m"})))
        assert other.get(model_fp, 1) is None
        other.put(model_fp, 1, "TransE based model", ["MAP"], [0.7], 11.0)
        assert ExecutionCache(path, fingerprint).get(model_fp, 1) is None
        assert ExecutionCache(path, run_fingerprint(_experiment(dataset={"name": "ml-1m"}))) \
            .get(model_fp, 1) == ([0.7], 11.0)

        # A metric-name mismatch is a miss (defensive guard).
        same = ExecutionCache(path, run_fingerprint(_experiment(dataset={"name": "ml-1m"})))
        assert same.get(model_fp, 1, ["MAP", "nDCG"]) is None
        assert same.get(model_fp, 1, ["MAP"]) == ([0.7], 11.0)

        # A corrupt file starts fresh without raising.
        with open(path, "w", encoding="utf-8") as f:
            f.write("{not json")
        assert ExecutionCache(path, run_fingerprint(_experiment(dataset={"name": "ml-1m"}))) \
            .get(model_fp, 1) is None

        # A JSON file that is not an object starts fresh.
        with open(path, "w", encoding="utf-8") as f:
            json.dump([1, 2, 3], f)
        assert ExecutionCache(path, run_fingerprint(_experiment(dataset={"name": "ml-1m"}))) \
            .get(model_fp, 1) is None

        # A wrong format version starts fresh.
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"version": CACHE_VERSION + 1, "run_fingerprint": fingerprint,
                       "entries": {}}, f)
        fresh = ExecutionCache(path, fingerprint)
        assert fresh.get(model_fp, 1) is None


def test_resumed_run_matches_uninterrupted() -> None:
    """Simulate an interrupted experiment and resume it from the cache.

    Two fake models run over two folds. The first run 'crashes' after the
    first (model, fold) pair; the resumed run must recompute only the pairs
    that were never completed and end up with exactly the results -- metric
    values and execution times -- of an uninterrupted run.
    """
    experiment = _experiment()
    fingerprint = run_fingerprint(experiment)
    models = [
        _model(name="transE", parameters={"embedding_dim": 150, "epochs": 25, "seed": 42}),
        _model(name="tuckER", parameters={"embedding_dim": 200, "epochs": 25, "seed": 42}),
    ]
    metric_names = ["MAP", "nDCG"]

    def simulate(path: str, interrupt_after: int | None):
        """Run the fold/model loop; 'crash' after ``interrupt_after`` pairs."""
        results, executions, trained = {}, {}, []
        cache = ExecutionCache(path, fingerprint)
        done = 0
        for fold in (1, 2):
            for model_config in models:
                model_fp = model_fingerprint(model_config)
                cached = cache.get(model_fp, fold, metric_names)
                if cached is not None:
                    metric_vals, execution_time = cached
                else:
                    if interrupt_after is not None and done >= interrupt_after:
                        raise KeyboardInterrupt("simulated crash")
                    # Deterministic fake 'training' output per pair.
                    seed = sum(ord(c) for c in model_config["name"]) + fold
                    metric_vals = [round((seed * 7 + 1) / 13.0, 6), round((seed * 5 + 2) / 9.0, 6)]
                    execution_time = float(seed)
                    trained.append((model_config["name"], fold))
                    cache.put(model_fp, fold, model_config["name"],
                              metric_names, metric_vals, execution_time)
                    done += 1
                results.setdefault(model_config["name"], []).append(metric_vals)
                executions.setdefault(model_config["name"], []).append(execution_time)
        return results, executions, trained

    with tempfile.TemporaryDirectory() as tmp:
        # Uninterrupted reference run, over its own cache file.
        ref_results, ref_executions, ref_trained = \
            simulate(str(Path(tmp) / "reference.json"), interrupt_after=None)
        assert len(ref_trained) == 4  # 2 models x 2 folds, all trained

        # First run crashes after the first pair; its cache holds one entry.
        cache_path = str(Path(tmp) / "cache.json")
        try:
            simulate(cache_path, interrupt_after=1)
            raise AssertionError("expected the simulated crash")
        except KeyboardInterrupt:
            pass
        with open(cache_path, encoding="utf-8") as f:
            assert len(json.load(f)["entries"][model_fingerprint(models[0])]["folds"]) == 1

        # Resumed run: recomputes only the three missing pairs and matches
        # the uninterrupted reference exactly.
        res_results, res_executions, res_trained = simulate(cache_path, interrupt_after=None)
        assert res_results == ref_results
        assert res_executions == ref_executions
        assert sorted(res_trained) == sorted(ref_trained[1:])  # only the missing pairs


if __name__ == "__main__":
    for test in (test_run_fingerprint, test_model_fingerprint, test_round_trip,
                 test_isolation, test_invalidations,
                 test_resumed_run_matches_uninterrupted):
        test()
        print(f"OK: {test.__name__}")
    print("All execution cache checks passed.")