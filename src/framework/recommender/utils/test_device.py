"""Device-resolution checks for the shared torch device helpers.

Run with::

    python3 -m framework.recommender.utils.test_device

from the repository root, or directly -- the file bootstraps ``sys.path``
when executed as a plain script.

The checks pin the degradation order ``cuda -> mps -> cpu`` that every
torch-based recommender model must follow:

* ``resolve_device`` honours an explicit device string verbatim and, for
  ``"auto"``, prefers CUDA, then Apple MPS, then CPU. Accelerator
  availability is monkeypatched so the full order can be verified on any
  host (this one may have neither MPS nor a CUDA GPU).
* ``resolve_sparse_device`` keeps sparse adjacency tensors on the CPU when
  the model runs on MPS (the MPS backend has no sparse-matmul kernel) and
  shares the model device otherwise.
* Every torch-based model class -- the pykeen-based KGE models, the
  hand-written torch models and coLaKG -- accepts a ``device`` parameter
  defaulting to ``"auto"``, so they all go through the shared resolver.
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
from framework.recommender.utils.device import resolve_device, resolve_sparse_device


class _FakeMPS:
    """Stands in for ``torch.backends.mps`` with a controllable availability."""

    def __init__(self, available):
        self._available = available

    def is_available(self):
        return self._available


def _check_explicit_devices():
    """An explicit device string is honoured verbatim, on any host."""
    for name in ("cpu", "cuda", "mps"):
        got = resolve_device(name)
        assert got == torch.device(name), f"resolve_device({name!r}) -> {got}"


def _check_auto_order():
    """``auto`` degrades cuda -> mps -> cpu."""
    # CUDA wins even when MPS is available too.
    with mock.patch("torch.cuda.is_available", return_value=True), \
            mock.patch.object(torch.backends, "mps", _FakeMPS(True), create=True):
        got = resolve_device("auto")
        assert got == torch.device("cuda"), f"cuda+mps available -> {got}"

    # Without CUDA, MPS is used when available.
    with mock.patch("torch.cuda.is_available", return_value=False), \
            mock.patch.object(torch.backends, "mps", _FakeMPS(True), create=True):
        got = resolve_device("auto")
        assert got == torch.device("mps"), f"mps only -> {got}"

    # Without any accelerator, CPU.
    with mock.patch("torch.cuda.is_available", return_value=False), \
            mock.patch.object(torch.backends, "mps", _FakeMPS(False), create=True):
        got = resolve_device("auto")
        assert got == torch.device("cpu"), f"no accelerator -> {got}"


def _check_sparse_device():
    """Sparse adjacency stays on CPU under MPS, shares the model device otherwise."""
    assert resolve_sparse_device(torch.device("mps")) == torch.device("cpu")
    assert resolve_sparse_device(torch.device("cuda")) == torch.device("cuda")
    assert resolve_sparse_device(torch.device("cpu")) == torch.device("cpu")
    assert resolve_sparse_device(None) is None


def _check_model_wiring():
    """Every torch-based model accepts ``device`` and defaults it to ``auto``."""
    torch_models = [
        # pykeen-based KGE models
        "transE", "transH", "transR", "transD", "rotatE", "tuckER",
        "distMult", "rESCAL", "complEx",
        # hand-written torch models
        "bPRMF", "cFKG", "cKE", "kGAT",
        # LLM-semantic GNN model
        "coLaKG",
    ]
    for name in torch_models:
        entry = model2class[name]
        module = importlib.import_module(
            f"framework.recommender.models.{entry['submodule']}")
        cls = getattr(module, entry["class"])
        params = inspect.signature(cls.__init__).parameters
        assert "device" in params, f"{name}.__init__ has no device parameter"
        default = params["device"].default
        assert default == "auto", \
            f"{name} device default is {default!r}, expected 'auto'"


def main():
    print("device resolution checks")
    _check_explicit_devices()
    _check_auto_order()
    _check_sparse_device()
    _check_model_wiring()
    print("all device resolution checks passed")


if __name__ == "__main__":
    main()