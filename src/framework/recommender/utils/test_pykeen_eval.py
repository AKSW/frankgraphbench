"""MPS-safe evaluation sizing checks for the pykeen-based recommenders.

Run with::

    python3 -m framework.recommender.utils.test_pykeen_eval

from the repository root, or directly -- the file bootstraps ``sys.path``
when executed as a plain script.

The checks pin the evaluation protections from
``framework.recommender.utils.pykeen_eval``:

* ``resolve_eval_sizing`` returns batch/slice bounds on *every* device whose
  peak intermediate tensor (``batch_size * slice_size * embedding_dim``) and
  scores tensor (``batch_size * num_entities``) both stay below the 32-bit
  limit -- a hard kernel requirement on MPS and a memory-safe bound on
  CUDA/CPU -- and the bounds are device-independent. The RefSeer case --
  32 x 3,396,083 x 150 = 16,301,198,400 elements, the exact numel of the
  reported MPS failure -- is pinned explicitly.
* ``resolve_evaluator`` returns the plain ``RankBasedEvaluator`` on
  CUDA/CPU and the CPU-retry ``MpsSafeRankBasedEvaluator`` on MPS, always
  with the sizing bounds.
* ``MpsSafeRankBasedEvaluator`` retries the evaluation on CPU exactly once
  when an MPS kernel raises ``NotImplementedError`` (as MPS does for
  tensors requiring 64-bit indexing), and re-raises device-independent
  errors unchanged.
* Every pykeen-based model wires ``resolve_evaluator`` into its
  ``pipeline()`` call.
"""

import importlib
import inspect
import sys
from pathlib import Path
from unittest import mock

if __package__ in (None, ""):
    # Executed as a plain script: put ``src`` on the path so the package
    # imports without an editable install.
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import torch

from framework.recommender.model2class import model2class
from framework.recommender.utils.pykeen_eval import (
    MPS_INDEX_LIMIT,
    MpsSafeRankBasedEvaluator,
    resolve_eval_sizing,
    resolve_evaluator,
)
from pykeen.evaluation import RankBasedEvaluator


def _check_all_devices_sized():
    """The sizing bound applies on every device; only MPS adds the CPU-retry."""
    num_entities, dim = 3_396_083, 150
    # Sizing is returned (never None) and is device-independent.
    mps_sizing = resolve_eval_sizing(torch.device("mps"), num_entities, dim)
    cpu_sizing = resolve_eval_sizing(torch.device("cpu"), num_entities, dim)
    cuda_sizing = resolve_eval_sizing(torch.device("cuda"), num_entities, dim)
    str_sizing = resolve_eval_sizing("mps", num_entities, dim)
    assert mps_sizing == cpu_sizing == cuda_sizing == str_sizing, \
        "sizing must be device-independent"
    assert set(mps_sizing) == {"batch_size", "slice_size"}, f"sizing keys: {mps_sizing}"

    # The evaluator choice is device-dependent: MPS adds the CPU-retry.
    mps_eval, mps_kwargs = resolve_evaluator(torch.device("mps"), num_entities, dim)
    assert mps_eval is MpsSafeRankBasedEvaluator, f"mps evaluator: {mps_eval}"
    assert mps_kwargs == mps_sizing, f"mps kwargs: {mps_kwargs}"
    for dev in (torch.device("cuda"), torch.device("cpu")):
        evaluator, kwargs = resolve_evaluator(dev, num_entities, dim)
        assert evaluator is RankBasedEvaluator, f"{dev} evaluator: {evaluator}"
        assert kwargs == cuda_sizing, f"{dev} kwargs: {kwargs}"


def _check_refseer_sizing():
    """The RefSeer/transE case: the unsliced tensor needs 64-bit indexing."""
    # Unbounded: 32 * 3,396,083 * 150 = 16,301,198,400 elements -- the
    # exact numel from the reported MPS failure, ~7.6x over the limit.
    num_entities, dim = 3_396_083, 150
    assert 32 * num_entities * dim > MPS_INDEX_LIMIT

    sizing = resolve_eval_sizing(torch.device("mps"), num_entities, dim)
    batch, slice_ = sizing["batch_size"], sizing["slice_size"]
    # Bound the per-slice interaction tensor (with safety margin) and the
    # final scores tensor.
    assert batch * slice_ * dim <= MPS_INDEX_LIMIT // 2, \
        f"peak intermediate {batch * slice_ * dim} exceeds safe budget"
    assert batch * num_entities <= MPS_INDEX_LIMIT, \
        f"scores tensor {batch * num_entities} exceeds limit"
    assert slice_ <= num_entities and slice_ % 32 == 0, \
        f"slice {slice_} not a bounded multiple of 32"
    # The RefSeer numbers: the batch stays at pykeen's MPS default and the
    # slice is rounded down to a multiple of 32.
    assert batch == 32 and slice_ == 223_680, f"unexpected sizing {sizing}"


def _check_sizing_edge_cases():
    """Small graphs slice away entirely; extreme dims still respect the bound."""
    # Tiny graph: the slice covers all entities (slicing becomes a no-op).
    sizing = resolve_eval_sizing(torch.device("mps"), 500, 50)
    assert sizing["batch_size"] == 32 and sizing["slice_size"] == 500, \
        f"tiny graph sizing: {sizing}"

    # Extreme embedding dim: the slice shrinks, the bound still holds.
    sizing = resolve_eval_sizing(torch.device("mps"), 100_000, 10_000_000)
    batch, slice_ = sizing["batch_size"], sizing["slice_size"]
    assert batch * slice_ * 10_000_000 <= MPS_INDEX_LIMIT // 2, \
        f"extreme-dim sizing: {sizing}"

    # Extreme num_entities: the batch itself is capped so that the
    # (batch, num_entities) scores tensor stays indexable.
    sizing = resolve_eval_sizing(torch.device("mps"), 100_000_000, 150)
    assert sizing["batch_size"] * 100_000_000 <= MPS_INDEX_LIMIT, \
        f"extreme-entity sizing: {sizing}"


class _FakeModel:
    """Minimal stand-in exposing the ``device`` attribute models have."""

    def __init__(self, device):
        self.device = device


def _check_evaluator_cpu_fallback():
    """An MPS ``NotImplementedError`` triggers exactly one CPU retry."""
    calls = []

    def _fake_evaluate(self, *args, **kwargs):
        calls.append(kwargs.get("device"))
        if len(calls) == 1:
            raise NotImplementedError(
                "MPS norm: tensors requiring 64-bit indexing are not supported"
            )
        return "result"

    with mock.patch.object(RankBasedEvaluator, "evaluate", _fake_evaluate):
        evaluator = MpsSafeRankBasedEvaluator()
        got = evaluator.evaluate(
            model=_FakeModel(torch.device("mps")), mapped_triples=None
        )
    assert got == "result", f"cpu retry result: {got}"
    assert calls == [None, torch.device("cpu")], f"retry devices: {calls}"

    # A device-independent error on CUDA is re-raised, without a CPU retry.
    calls.clear()

    def _always_fail(self, *args, **kwargs):
        calls.append(kwargs.get("device"))
        raise NotImplementedError("relation prediction is not supported")

    with mock.patch.object(RankBasedEvaluator, "evaluate", _always_fail):
        evaluator = MpsSafeRankBasedEvaluator()
        try:
            evaluator.evaluate(
                model=_FakeModel(torch.device("cuda")), mapped_triples=None
            )
        except NotImplementedError:
            pass
        else:
            raise AssertionError("cuda NotImplementedError should propagate")
    assert calls == [None], f"unexpected retry on cuda: {calls}"


def _check_model_wiring():
    """Every pykeen-based model wires the evaluator into its pipeline call."""
    pykeen_models = [
        "transE", "transH", "transR", "transD", "rotatE", "tuckER",
        "distMult", "rESCAL", "complEx",
    ]
    for name in pykeen_models:
        entry = model2class[name]
        module = importlib.import_module(
            f"framework.recommender.models.{entry['submodule']}")
        cls = getattr(module, entry["class"])
        source = inspect.getsource(cls.fit)
        assert "resolve_evaluator" in source, \
            f"{name}.fit does not resolve the evaluator"
        assert "evaluator_kwargs=evaluator_kwargs" in source, \
            f"{name}.fit does not pass evaluator_kwargs to pipeline()"


def main():
    print("pykeen evaluation sizing checks")
    _check_all_devices_sized()
    _check_refseer_sizing()
    _check_sizing_edge_cases()
    _check_evaluator_cpu_fallback()
    _check_model_wiring()
    print("all pykeen evaluation sizing checks passed")


if __name__ == "__main__":
    main()