"""MPS-safe evaluation sizing for the pykeen-based KGE recommenders.

Pykeen's rank-based evaluation scores every test triple against *all*
entities. For interaction-based models this materialises an intermediate
tensor of shape ``(batch_size, num_entities, embedding_dim)`` per batch (the
broadcast sum ``h + r - t`` in TransE-style scoring).

The Apple Metal (MPS) backend implements its kernels with 32-bit indexing:
tensors with more than ``2**31 - 1`` elements require 64-bit indexing, which
MPS kernels such as ``torch.Tensor.norm`` reject with::

    NotImplementedError: MPS norm: tensors requiring 64-bit indexing are
    not supported (numel=...)

None of pykeen's recovery mechanisms catch that MPS error: the
``maximize_memory_utilization`` decorator only traps OOM ``RuntimeError``s,
the evaluator's CPU fallback only traps ``MemoryError``s, and the
``evaluation_fallback`` pipeline flag is not wired up in pykeen 1.11. The
unbounded tensor is also a memory problem on the other backends: on CUDA it
surfaces as an OOM error (recoverable, but only after repeated allocation
attempts), and on CPU as a ``MemoryError`` from which the evaluator does
*not* fall back (it is already on CPU). A large-entity dataset such as
RefSeer (~3.4M entities) therefore needs a tens-of-gigabyte tensor on any
device unless the evaluation is bounded.

This module provides two belt-and-braces protections:

* :func:`resolve_eval_sizing` computes evaluation ``batch_size`` /
  ``slice_size`` bounds that keep every intermediate tensor comfortably
  below the 32-bit limit. On MPS the limit is a hard kernel requirement; on
  CUDA and CPU the same budget is a conservative memory-safe bound, so
  machines with limited VRAM/RAM can still run large-dataset evaluation
  instead of attempting a tens-of-gigabyte tensor. Slicing is exact, so the
  metrics are unchanged.
* :class:`MpsSafeRankBasedEvaluator` (used on MPS) retries the evaluation on
  CPU once when an MPS kernel still raises ``NotImplementedError`` (e.g. for
  models whose interaction tensors are shaped differently).

:func:`resolve_evaluator` combines both into an ``(evaluator, kwargs)`` pair
that can be passed straight to :func:`pykeen.pipeline.pipeline`.
"""

import logging

import torch
from pykeen.evaluation import RankBasedEvaluator

logger = logging.getLogger(__name__)

# The 32-bit tensor size limit (``2**31 - 1`` elements). On Apple MPS this is
# a hard kernel requirement -- the backend indexes tensors with 32 bits, so
# anything larger needs 64-bit indexing its kernels (e.g. ``norm`` with a
# ``dim``) do not support. On CUDA/CPU the same budget is reused as a
# conservative memory-safe bound for the evaluation tensor.
MPS_INDEX_LIMIT = 2**31 - 1

# pykeen's automatic evaluation batch size on non-CUDA devices, and the
# quantum it halves batch/slice sizes in.
DEFAULT_BATCH_SIZE = 32
_SIZE_QUANTUM = 32

# Fraction of the 32-bit indexing limit that intermediate tensors may use;
# ``0.5`` leaves a 2x margin for auxiliary tensors kernels may build.
DEFAULT_SAFETY = 0.5


def resolve_eval_sizing(
    device: torch.device | str | None,
    num_entities: int,
    embedding_dim: int,
    batch_size: int = DEFAULT_BATCH_SIZE,
    safety: float = DEFAULT_SAFETY,
) -> dict[str, int]:
    """Bound evaluation batch/slice sizes so the evaluation tensor stays safe.

    The bound applies on every device:

    * On Apple MPS the 32-bit indexing limit (``MPS_INDEX_LIMIT`` elements) is
      a hard kernel requirement -- larger tensors raise ``NotImplementedError``.
    * On CUDA and CPU the same budget is a conservative memory-safe bound: it
      keeps the largest evaluation tensor in the few-gigabyte range instead of
      the tens-of-gigabyte blowup an unbounded run would attempt, so machines
      with limited VRAM/RAM can still run large-dataset evaluation.

    Slicing is exact (each ``(triple, entity)`` score is computed
    independently), so the evaluation metrics are unchanged by the bound.

    :param device: the device evaluation runs on; used for logging only, the
        sizing math is device-independent.
    :param num_entities: the number of entities ranked during evaluation.
    :param embedding_dim: the model's embedding dimension.
    :param batch_size: the evaluation batch size to bound (pykeen's default on
        non-CUDA devices is 32).
    :param safety: fraction of the limit to allow for the largest intermediate
        tensor; ``0.5`` leaves a 2x margin.
    :return: ``{"batch_size": ..., "slice_size": ...}``.
    """
    if isinstance(device, str):
        device = torch.device(device)
    device_type = device.type if device is not None else "unknown"

    num_entities = max(1, int(num_entities))
    embedding_dim = max(1, int(embedding_dim))
    budget = int(MPS_INDEX_LIMIT * safety)

    # The final scores tensor has shape (batch_size, num_entities); keep it
    # below the limit as well, not just the per-slice interaction tensor.
    batch_size = max(1, min(int(batch_size), MPS_INDEX_LIMIT // num_entities))

    # With slicing, the largest intermediate tensor per scoring call is the
    # broadcast interaction of shape (batch_size, slice_size, embedding_dim).
    max_slice_size = budget // (batch_size * embedding_dim)
    # Round the slice down to a multiple of the quantum -- rounding down only
    # shrinks the tensor, so the bound is preserved. A zero result (tiny
    # budget) falls back to a single entity.
    slice_size = max(1, min(num_entities, (max_slice_size // _SIZE_QUANTUM) * _SIZE_QUANTUM))

    # Final guard: shrink the batch (never below 1) if the product still
    # overshoots the safe budget.
    while batch_size > 1 and batch_size * slice_size * embedding_dim > budget:
        batch_size //= 2

    logger.info(
        "Bounded evaluation on %s to batch_size=%d, slice_size=%d "
        "(peak intermediate tensor %d elements, limit %d).",
        device_type,
        batch_size,
        slice_size,
        batch_size * slice_size * embedding_dim,
        MPS_INDEX_LIMIT,
    )
    return {"batch_size": batch_size, "slice_size": slice_size}


class MpsSafeRankBasedEvaluator(RankBasedEvaluator):
    """:class:`~pykeen.evaluation.RankBasedEvaluator` with a CPU retry on MPS.

    Some MPS kernels reject large tensors with ``NotImplementedError`` rather
    than an OOM ``RuntimeError``, from which pykeen's automatic size reduction
    (and the ``evaluation_fallback`` flag) cannot recover. This evaluator
    catches that error and reruns the evaluation on CPU once, leaving training
    untouched. Device-independent ``NotImplementedError``s (e.g. relation
    prediction) are re-raised by the CPU attempt as well.
    """

    def evaluate(self, *args, **kwargs):
        try:
            return super().evaluate(*args, **kwargs)
        except NotImplementedError as error:
            # The pipeline calls evaluate() with keyword arguments; support
            # positional ones too so the failed device can be identified.
            model = kwargs.get("model")
            if model is None and args:
                model = args[0]
            device = kwargs.get("device")
            if device is None and model is not None:
                device = getattr(model, "device", None)
            if device is None or getattr(device, "type", device) != "mps":
                raise
            logger.warning(
                "Evaluation on MPS failed with %s; retrying on CPU. This will "
                "incur heavy runtime costs for reasonably sized datasets and "
                "models.",
                error,
            )
            # Release the (possibly large) MPS allocations before retrying.
            if torch.backends.mps.is_available():
                torch.mps.empty_cache()
            kwargs["device"] = torch.device("cpu")
            return super().evaluate(*args, **kwargs)


def resolve_evaluator(
    device: torch.device | str | None,
    num_entities: int,
    embedding_dim: int,
) -> tuple[type[RankBasedEvaluator], dict[str, int]]:
    """Pick the evaluator and its sizing kwargs for a pipeline run.

    The evaluation sizing bound applies on every device (cf.
    :func:`resolve_eval_sizing`). Only the Apple MPS backend additionally
    gets the CPU-retry evaluator, because its kernels can reject large
    tensors with ``NotImplementedError`` from which pykeen cannot recover.

    :param device: the device the pipeline runs on.
    :param num_entities: the number of entities in the training triples.
    :param embedding_dim: the model's embedding dimension.
    :return: an ``(evaluator_class, evaluator_kwargs)`` pair, where
        ``evaluator_kwargs`` carries the explicit ``batch_size`` /
        ``slice_size`` bounds on every device.
    """
    sizing = resolve_eval_sizing(device, num_entities, embedding_dim)
    dev = torch.device(device) if isinstance(device, str) else device
    if dev is not None and dev.type == "mps":
        return MpsSafeRankBasedEvaluator, sizing
    return RankBasedEvaluator, sizing