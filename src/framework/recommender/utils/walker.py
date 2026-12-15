# Code extracted from: https://raw.githubusercontent.com/benedekrozemberczki/karateclub/master/karateclub/utils/walker.py

import atexit
import os
import random
import tempfile
import warnings
from collections.abc import Callable
from functools import partial

import networkx as nx
import numpy as np
from tqdm import tqdm

# Parent-side globals used by the copy-on-write fast path of the *legacy*
# parallel walker. On ``fork`` start methods the worker processes inherit
# these without copying the (potentially large) graph object. The preferred
# fast path of :func:`parallel_random_walks` does not need them: it shares
# the graph through a :mod:`multiprocessing.shared_memory` block instead.
_SHARED_GRAPH = None
_SHARED_START_NODES = None
# Node -> integer index map for the streaming copy-on-write worker (the walk
# corpus stores integer indices, so the label-based legacy workers need the
# map to translate the walks they draw).
_SHARED_INDEX_MAP = None


def random_walks(graph, n_walks: int = 1, walk_len: int = 10, start_nodes=None,
                 p: float = 1.0, q: float = 1.0, seed=None):
    """Run truncated random walks on ``graph``.

    This is a dependency-free replacement for the external ``graph-walker``
    library: it relies only on ``numpy`` / ``networkx`` / ``tqdm`` and returns
    native node ids -- whatever the graph uses as labels (integers, strings, or
    the framework's ``Node`` objects).

    :param graph: a NetworkX graph (undirected, weighted or unweighted)
    :param n_walks: number of walks to sample from each start node
    :param walk_len: number of *hops* per walk; a walk stops early at a dead
        end, so it may be shorter than ``walk_len``
    :param start_nodes: optional iterable of start nodes; defaults to every node
    :param p: return parameter of the Node2Vec second-order walk
    :param q: in-out parameter of the Node2Vec second-order walk
        (``p == q == 1`` -- the default -- yields a first-order uniform walk)
    :param seed: optional integer that seeds a *local* ``numpy`` Generator so
        the walks are reproducible. When ``None`` (the default) the numpy global
        RNG is used unchanged, preserving prior behavior.
    :return: a list of walks, each a list of node ids beginning with its
        start node
    """
    if seed is not None:
        rng = np.random.default_rng(seed)
    else:
        rng = np.random
    if start_nodes is None:
        start_nodes = list(graph.nodes())

    biased = p != 1.0 or q != 1.0
    walks = []
    for node in tqdm(start_nodes, total=len(start_nodes), desc="running random walks"):
        for _ in range(n_walks):
            walks.append(_do_walk(graph, node, walk_len, p, q, biased, rng))

    return walks


def parallel_random_walks(graph, n_walks: int = 1, walk_len: int = 10, start_nodes=None,
                          p: float = 1.0, q: float = 1.0, seed=None, workers=None):
    """Run truncated random walks on ``graph`` across multiple processes.

    This is the multi-process counterpart of :func:`random_walks`, intended for
    the DeepWalk / Node2Vec and CoLaKG pipelines where the walk phase dominates
    training time. It fans the start nodes out over worker processes, so the
    CPU-bound walk phase runs in parallel.

    Fast path (shared memory): the graph is flattened once into CSR-style
    numpy arrays (``indptr`` / ``indices``, plus ``weights`` for the biased
    Node2Vec walk) inside a :mod:`multiprocessing.shared_memory` block. Every
    worker attaches to the block *by name* and reads the arrays in place, so
    the graph is shared -- never pickled or copied -- and the RAM footprint
    does not grow with the worker count. This works on Linux and macOS with
    both the ``fork`` and ``spawn`` start methods. When the block cannot be
    created (e.g. a restricted ``/dev/shm``) or the graph is not a simple
    undirected NetworkX graph, a :class:`RuntimeWarning` is emitted and the
    call degrades to the legacy paths below.

    Legacy paths: on ``fork`` start methods the (potentially large) graph is
    published to the workers through a parent-side global and read by every
    child **copy-on-write** rather than being pickled and copied into each
    process through the IPC pipe, so the per-worker task arguments are just
    small integer ranges. On platforms that cannot fork, the graph is shipped
    inside the pickled task arguments instead -- correct everywhere, just less
    memory-efficient. Both legacy paths may effectively duplicate the graph in
    the worker processes (CPython's reference counting dirties the pages a
    worker touches), so their default worker budget is smaller.

    The default worker count is **half of the available CPU cores** on the
    shared-memory path and **a quarter of the available CPU cores**
    (``multiprocess.cpu_count()``) on the legacy paths; pass ``workers`` to
    override it. When the resolved count is below 2 or there are fewer than
    two start nodes the call runs in the main process instead, so this
    function is always safe to call.

    Reproducibility: when ``seed`` is given, each start node derives its own
    RNG from the pair ``(seed, node_index)`` (see :func:`_node_rng`), where
    ``node_index`` is the node's position in ``start_nodes``. Because a node's
    walks depend only on that position -- not on which worker or chunk
    processed it -- the output is **identical regardless of the number of
    workers** (including the in-process fallback and the shared-memory fast
    path). Note this per-node seeding scheme differs from the legacy
    single-RNG stream of :func:`random_walks`, so a parallel run is not
    byte-for-byte identical to a legacy sequential run for the same seed; it
    is fully reproducible and worker-count independent instead. With
    ``seed is None`` the walk order is left nondeterministic.

    The arguments ``graph``, ``n_walks``, ``walk_len``, ``start_nodes``, ``p``,
    ``q`` and ``seed`` otherwise have the same meaning as in :func:`random_walks`.

    :param workers: number of worker processes; defaults to
        ``multiprocess.cpu_count() // 2`` (shared-memory path) or
        ``multiprocess.cpu_count() // 4`` (legacy paths)
    :return: a list of walks, each a list of node ids beginning with its
        start node, in the same order as the (sequential) ``start_nodes``
    """
    if start_nodes is None:
        start_nodes = list(graph.nodes())
    start_nodes = list(start_nodes)

    if workers is not None and (
            isinstance(workers, bool) or not isinstance(workers, int) or workers < 1):
        raise ValueError(
            f"parallel_random_walks: workers must be a positive integer, "
            f"got {workers!r}")

    biased = p != 1.0 or q != 1.0

    # Fast path: only worth attempting when the resolved worker budget
    # actually buys parallelism. The shared-memory block is created here;
    # when it is unavailable (or the graph shape is unsupported) a
    # RuntimeWarning explains the degradation and the legacy paths take over.
    if (workers is None or workers >= 2) and len(start_nodes) >= 2:
        budget = workers if workers is not None else _shared_default_workers()
        if budget >= 2:
            shared = _try_shared_walk_block(graph, start_nodes, biased)
            if shared is not None:
                try:
                    return _run_shared_walk_pool(
                        shared, start_nodes, n_walks, walk_len,
                        p, q, biased, seed, budget)
                finally:
                    _close_and_unlink(shared["shm"])

    # Legacy paths. Without the shared block the graph may be duplicated in
    # every worker, so the default budget stays at a quarter of the cores.
    if workers is None:
        workers = _legacy_default_workers()

    # Fewer than two workers or fewer than two start nodes: nothing to parallelise,
    # so run the same per-node-seeded loop in the main process. This keeps the
    # result worker-count independent even in the fallback.
    if workers < 2 or len(start_nodes) < 2:
        return _walks_for_nodes(graph, list(start_nodes), n_walks, walk_len,
                                p, q, biased, seed, 0)

    global _SHARED_GRAPH, _SHARED_START_NODES
    import multiprocess  # lazy: keeps the module importable without the dependency

    n = len(start_nodes)
    chunk_size = max((n + workers - 1) // workers, 1)
    tasks = [
        (i * chunk_size, min((i + 1) * chunk_size, n), n_walks, walk_len,
         p, q, biased, seed, i * chunk_size)
        for i in range(workers)
    ]

    start_method = multiprocess.get_start_method(allow_none=True)
    if start_method == "fork" or start_method is None:
        # Copy-on-write fast path: the large graph is published as a parent-side
        # global that ``fork`` children inherit without copying. Task args carry
        # only the integer ranges.
        _SHARED_GRAPH = graph
        _SHARED_START_NODES = start_nodes
        worker = _cow_walk_worker
    else:
        # Non-fork start method: children do not inherit the parent's address
        # space, so ship the graph in the (pickled) task args. Correct everywhere,
        # just less memory-efficient.
        _SHARED_GRAPH = None
        _SHARED_START_NODES = None
        tasks = [(graph, start_nodes, *task) for task in tasks]
        worker = _pickled_walk_worker

    with multiprocess.Pool(workers) as pool:
        chunk_walks = list(
            tqdm(pool.map(worker, tasks), total=len(tasks),
                 desc="running random walks (parallel)")
        )

    walks = []
    for result in chunk_walks:
        walks.extend(result)

    # Drop the shared references so the graph can be garbage-collected after the
    # pool is torn down.
    _SHARED_GRAPH = None
    _SHARED_START_NODES = None
    return walks


def _shared_default_workers():
    """Default worker budget for the shared-memory path: half of the cores.

    The graph lives once in a shared-memory block that every worker reads in
    place, so the RAM footprint does not scale with the worker count and the
    budget may be larger than on the legacy paths.
    """
    import multiprocess  # lazy: keeps the module importable without the dep
    return multiprocess.cpu_count() // 2


def _legacy_default_workers():
    """Default worker budget for the legacy paths: a quarter of the cores.

    Without the shared block the graph may effectively be duplicated in every
    worker (copy-on-write pages go dirty as the workers read them, and the
    non-fork path pickles the graph into the tasks), so the budget stays
    small.
    """
    import multiprocess  # lazy: keeps the module importable without the dep
    return multiprocess.cpu_count() // 4


def _close_and_unlink(block):
    """Close and unlink a shared-memory block, tolerating an already-removed name."""
    try:
        block.close()
    finally:
        try:
            block.unlink()
        except FileNotFoundError:
            pass


def _try_shared_walk_block(graph, start_nodes, biased):
    """Flatten ``graph`` into a shared-memory CSR block for the walker fast path.

    The block lays out numpy arrays back to back::

        indptr (int64, n_nodes + 1) | indices (int64, n_edges)
        | weights (float64, n_edges; only when ``biased``)
        | start_indices (int64, len(start_nodes))

    ``indptr`` / ``indices`` are the CSR adjacency of the (simple, undirected)
    graph, with each row in ``graph.neighbors`` order, so a worker reading the
    block sees exactly the same neighbour sequence -- and draws the same walks
    with the same per-node RNG -- as the sequential core. ``weights`` mirrors
    the edge weights the biased (Node2Vec) walk would compute.
    ``start_indices`` maps each position of ``start_nodes`` to its CSR node
    index.

    Returns a dict with the block handle, its name, the node count and the
    index -> label mapping, or ``None`` when the fast path is unavailable --
    in which case a :class:`RuntimeWarning` explains why and that the legacy
    paths may duplicate the graph in the worker processes. The caller owns the
    block and must :func:`_close_and_unlink` it.
    """
    if not isinstance(graph, nx.Graph) or graph.is_directed() or graph.is_multigraph():
        warnings.warn(
            "parallel_random_walks: the shared-memory fast path requires a "
            "simple undirected NetworkX graph; running the legacy parallel "
            "paths where the graph may be duplicated in the worker processes "
            "and RAM usage can grow with the number of workers.",
            RuntimeWarning, stacklevel=3)
        return None

    import multiprocessing.shared_memory as shm_mod

    nodes = list(graph.nodes())
    index = {node: i for i, node in enumerate(nodes)}
    n = len(nodes)

    # CSR rows must hold exactly the nodes ``graph.neighbors`` yields (the
    # legacy walker draws from that sequence): ``graph.degree`` counts a
    # self-loop twice while ``neighbors`` yields it once, so count the
    # adjacency directly instead of using the degree.
    degrees = np.fromiter((len(graph[node]) for node in nodes),
                          dtype=np.int64, count=n)
    n_edges = int(degrees.sum())
    off_indices = (n + 1) * 8
    off_weights = off_indices + n_edges * 8
    off_starts = off_weights + (n_edges * 8 if biased else 0)
    total = off_starts + len(start_nodes) * 8

    try:
        block = shm_mod.SharedMemory(create=True, size=total)
    except OSError as exc:
        warnings.warn(
            f"parallel_random_walks: could not create a shared-memory block "
            f"({exc}); running the legacy parallel paths where the graph may "
            f"be duplicated in the worker processes and RAM usage can grow "
            f"with the number of workers.",
            RuntimeWarning, stacklevel=3)
        return None

    try:
        indptr = np.frombuffer(block.buf, dtype=np.int64, count=n + 1)
        indptr[0] = 0
        np.cumsum(degrees, out=indptr[1:])

        indices = np.frombuffer(
            block.buf[off_indices:off_indices + n_edges * 8], dtype=np.int64)
        weights = None
        if biased:
            weights = np.frombuffer(
                block.buf[off_weights:off_weights + n_edges * 8],
                dtype=np.float64)
        start_indices = np.frombuffer(
            block.buf[off_starts:off_starts + len(start_nodes) * 8],
            dtype=np.int64)

        pos = indptr[:n].copy()
        for i, node in enumerate(nodes):
            nbs = [index[nb] for nb in graph.neighbors(node)]
            indices[pos[i]:pos[i] + len(nbs)] = nbs
            pos[i] += len(nbs)
        if biased:
            weight_fn = _get_weight_fn(graph)
            pos = indptr[:n].copy()
            for i, node in enumerate(nodes):
                w = weight_fn(graph.edges(node))
                weights[pos[i]:pos[i] + len(w)] = w
                pos[i] += len(w)
        for i, node in enumerate(start_nodes):
            start_indices[i] = index[node]

        # Release the numpy views: they export pointers into the block, which
        # would make a later ``close()`` raise BufferError.
        del indptr, indices, weights, start_indices
    except BaseException:
        _close_and_unlink(block)
        raise

    return {"shm": block, "name": block.name, "n_nodes": n, "labels": nodes}


def _run_shared_walk_pool(shared, start_nodes, n_walks, walk_len, p, q,
                          biased, seed, workers):
    """Fan the walks out over a pool that reads the shared CSR block.

    The workers return their slice of the walks as lists of integer node
    *indices*; the parent maps them back to the graph's node labels, so the
    return value is exactly what the legacy paths produce.
    """
    import multiprocess  # lazy: keeps the module importable without the dep

    labels = shared["labels"]
    n = len(start_nodes)
    chunk_size = max((n + workers - 1) // workers, 1)
    tasks = [
        (shared["name"], shared["n_nodes"], n, biased,
         i * chunk_size, min((i + 1) * chunk_size, n),
         n_walks, walk_len, p, q, seed)
        for i in range(workers)
    ]

    with multiprocess.Pool(workers) as pool:
        chunk_walks = list(
            tqdm(pool.map(_shm_walk_worker, tasks), total=len(tasks),
                 desc="running random walks (parallel)")
        )

    walks = []
    for result in chunk_walks:
        for walk in result:
            walks.append([labels[i] for i in walk])
    return walks


def _shm_walk_worker(task):
    """Shared-memory worker body for :func:`parallel_random_walks`.

    Attaches to the CSR block by name, walks the integer index range carried
    in the task with the same per-node RNG as the sequential core, and returns
    the walks as lists of integer node indices (the parent maps them back to
    labels). The numpy views are released before the block is closed --
    exported pointers would make ``close()`` raise.
    """
    (name, n_nodes, n_starts, biased, start, end,
     n_walks, walk_len, p, q, seed) = task
    from multiprocessing import shared_memory
    shm = shared_memory.SharedMemory(name=name)
    indptr = indices = weights = starts = None
    try:
        indptr = np.frombuffer(shm.buf, dtype=np.int64, count=n_nodes + 1)
        n_edges = int(indptr[n_nodes])
        off_indices = (n_nodes + 1) * 8
        off_weights = off_indices + n_edges * 8
        off_starts = off_weights + (n_edges * 8 if biased else 0)
        indices = np.frombuffer(
            shm.buf[off_indices:off_indices + n_edges * 8], dtype=np.int64)
        weights = (np.frombuffer(
            shm.buf[off_weights:off_weights + n_edges * 8], dtype=np.float64)
                   if biased else None)
        starts = np.frombuffer(
            shm.buf[off_starts:off_starts + n_starts * 8], dtype=np.int64)

        walks = []
        for pos in range(start, end):
            rng = _node_rng(seed, pos)
            node = int(starts[pos])
            for _ in range(n_walks):
                walks.append(_do_walk_shared(indptr, indices, weights, node,
                                             walk_len, biased, p, q, rng))
        return walks
    finally:
        indptr = indices = weights = starts = None
        shm.close()


def _do_walk_shared(indptr, indices, weights, node, walk_len: int,
                    biased: bool, p: float, q: float, rng) -> list:
    """A single truncated random walk over the shared CSR arrays.

    Index-based twin of :func:`_do_walk`: with ``biased=False`` (``p == q ==
    1``) this is the same first-order uniform walk, otherwise the same
    Node2Vec second-order walk -- drawing from the same neighbour sequence
    (the CSR rows preserve ``graph.neighbors`` order) with the same RNG, so
    the walks are identical to the label-based ones. ``rng`` is the per-node
    Generator from :func:`_node_rng`.
    """
    walk = [node]
    if not biased:
        for _ in range(walk_len):
            current = walk[-1]
            lo = indptr[current]
            hi = indptr[current + 1]
            if lo == hi:
                # Dead end: stop early. Callers tolerate short walks.
                break
            walk.append(int(rng.choice(indices[lo:hi])))
        return walk

    previous_node = None
    previous_node_neighbors = []
    for _ in range(walk_len):
        current = walk[-1]
        lo = indptr[current]
        hi = indptr[current + 1]
        if lo == hi:
            # Dead end: stop early.
            break
        current_node_neighbors = indices[lo:hi]
        probability = np.piecewise(
            weights[lo:hi],
            [
                current_node_neighbors == previous_node,
                np.isin(current_node_neighbors, previous_node_neighbors),
            ],
            [lambda w: w / p, lambda w: w, lambda w: w / q],
        )
        norm_probability = probability / sum(probability)
        walk.append(int(rng.choice(current_node_neighbors, size=1,
                                   p=norm_probability)[0]))
        previous_node_neighbors = current_node_neighbors
        previous_node = current

    return walk


def _cow_walk_worker(task) -> list:
    """Copy-on-write worker body for :func:`parallel_random_walks`.

    Reads the graph and start nodes from the parent-side globals
    ``_SHARED_GRAPH`` / ``_SHARED_START_NODES`` (inherited by ``fork`` children
    copy-on-write) and only the integer range from the task. This is the legacy
    fast path, used on ``fork``-capable platforms when the shared-memory block
    of :func:`parallel_random_walks` is unavailable.
    """
    start, end, n_walks, walk_len, p, q, biased, seed, offset = task
    nodes = _SHARED_START_NODES[start:end]
    return _walks_for_nodes(_SHARED_GRAPH, nodes, n_walks, walk_len,
                            p, q, biased, seed, offset)


def _pickled_walk_worker(task) -> list:
    """Pickled-argument worker body for :func:`parallel_random_walks`.

    Fallback for non-``fork`` start methods, where children do not inherit the
    parent address space: the graph and start-node list arrive inside the task
    tuple instead of via the shared globals.
    """
    graph, start_nodes, start, end, n_walks, walk_len, p, q, biased, seed, offset = task
    return _walks_for_nodes(graph, start_nodes[start:end], n_walks, walk_len,
                            p, q, biased, seed, offset)


def _walks_for_nodes(graph, nodes, n_walks: int, walk_len: int, p: float, q: float,
                     biased: bool, seed, offset) -> list:
    """Run ``n_walks`` walks for each node in ``nodes``.

    Shared by the in-process fallback and every parallel worker body. ``nodes`` is
    a slice of the start-node sequence and ``offset`` is the index of ``nodes[0]``
    within that sequence. Each node gets a reproducible RNG derived from
    ``(seed, its absolute index)`` via :func:`_node_rng`, so the walks do not
    depend on how the nodes were split across workers.
    """
    walks = []
    for local, node in enumerate(nodes):
        rng = _node_rng(seed, offset + local)
        for _ in range(n_walks):
            walks.append(_do_walk(graph, node, walk_len, p, q, biased, rng))
    return walks


def _node_rng(seed, node_index):
    """Return a per-node numpy Generator.

    With a given integer ``seed`` the Generator is derived deterministically from
    ``(seed, node_index)`` via :class:`numpy.random.SeedSequence`, so a node's
    walks are reproducible and independent of the worker / chunk layout. With
    ``seed is None`` an unseeded Generator is returned, matching the
    non-reproducible default of :func:`random_walks`.
    """
    if seed is None:
        return np.random.default_rng()
    spawned = np.random.SeedSequence([int(seed), int(node_index)]).spawn(1)
    return np.random.default_rng(spawned[0])


def _do_walk(graph, node, walk_len: int, p: float, q: float, biased: bool, rng) -> list:
    """A single truncated random walk of up to ``walk_len`` hops at ``node``.

    With ``biased=False`` (``p == q == 1``) this is a first-order uniform walk.
    Otherwise it is a Node2Vec second-order walk with return probability ``1/p``
    and in-out probability ``1/q``. ``rng`` is a numpy Generator (or the global
    ``np.random`` module) that provides the random draws.
    """
    walk = [node]
    if not biased:
        for _ in range(walk_len):
            neighbors = list(graph.neighbors(walk[-1]))
            if not neighbors:
                 # Dead end: stop early. Callers tolerate short walks.
                break
            walk.append(rng.choice(neighbors))
        return walk

    edge_fn = _get_edge_fn(graph)
    weight_fn = _get_weight_fn(graph)
    previous_node = None
    previous_node_neighbors = []
    for _ in range(walk_len):
        current_node = walk[-1]
        edges = edge_fn(current_node)
        if not edges:
             # Dead end: stop early.
            break
        current_node_neighbors = np.array([edge[1] for edge in edges])
        weights = weight_fn(edges)
        probability = np.piecewise(
            weights,
            [
                current_node_neighbors == previous_node,
                np.isin(current_node_neighbors, previous_node_neighbors),
            ],
            [lambda w: w / p, lambda w: w, lambda w: w / q],
        )
        norm_probability = probability / sum(probability)
        walk.append(rng.choice(current_node_neighbors, size=1, p=norm_probability)[0])
        previous_node_neighbors = current_node_neighbors
        previous_node = current_node

    return walk


class RandomWalker:
    """
    Class to do fast first-order random walks.

    Args:
        walk_length (int): Number of random walks.
        walk_number (int): Number of nodes in truncated walk.
    """

    def __init__(self, walk_length: int, walk_number: int):
        self.walk_length = walk_length
        self.walk_number = walk_number

    def do_walk(self, node: int) -> list[str]:
        """
        Doing a single truncated random walk from a source node.

        Arg types:
            * **node** *(int)* - The source node of the random walk.

        Return types:
            * **walk** *(list of strings)* - A single truncated random walk.
        """
        walk: list[int] = [node]
        for _ in range(self.walk_length - 1):
            nebs = [node for node in self.graph.neighbors(walk[-1])]
            if len(nebs) > 0:
                walk = walk + random.sample(nebs, 1)
        walk = [str(w) for w in walk]
        return walk

    def do_walks(self, graph):
        """
        Doing a fixed number of truncated random walk from every node in the graph.

        Arg types:
            * **graph** *(NetworkX graph)* - The graph to run the random walks on.
        """
        self.walks: list[list[str]] = []
        self.graph = graph
        for node in tqdm(self.graph.nodes()):
            for _ in range(self.walk_number):
                walk_from_node = self.do_walk(node)
                self.walks.append(walk_from_node)


def _check_value(value, name):
    try:
        _ = 1 / value

    except ZeroDivisionError:
        raise ValueError(
            f"The value of {name} is too small " f"or zero to be used in 1/{name}."
        )


def _undirected(node, graph) -> list[tuple]:
    edges = graph.edges(node)

    return edges


def _directed(node, graph) -> list[tuple]:
    edges = graph.out_edges(node, data=True)

    return edges


def _get_edge_fn(graph) -> Callable:
    fn = _directed if nx.classes.function.is_directed(graph) else _undirected

    fn = partial(fn, graph=graph)
    return fn


def _unweighted(edges: list[tuple]) -> np.ndarray:
    return np.ones(len(edges))


def _weighted(edges: list[tuple]) -> np.ndarray:
    weights = (edge[-1]["weight"] for edge in edges)

    return np.array([*weights])


def _get_weight_fn(graph) -> Callable:
    fn = _weighted if nx.classes.function.is_weighted(graph) else _unweighted

    return fn


class BiasedRandomWalker:
    """
    Class to do biased second order random walks.

    Args:
        walk_length (int): Number of random walks.
        walk_number (int): Number of nodes in truncated walk.
        p (float): Return parameter (1/p transition probability) to move towards previous node.
        q (float): In-out parameter (1/q transition probability) to move away from previous node.
    """

    walks: list
    graph: nx.classes.graph.Graph
    edge_fn: Callable
    weight_fn: Callable

    def __init__(self, walk_length: int, walk_number: int, p: float, q: float):
        self.walk_length = walk_length
        self.walk_number = walk_number

        _check_value(p, "p")
        self.p = p

        _check_value(q, "q")
        self.q = q

    def do_walk(self, node: int) -> list[str]:
        """
        Doing a single truncated second order random walk from a source node.

        Arg types:
            * **node** *(int)* - The source node of the random walk.

        Return types:
            * **walk** *(list of strings)* - A single truncated random walk.
        """
        walk = [node]
        previous_node = None
        previous_node_neighbors = []
        for _ in range(self.walk_length - 1):
            current_node = walk[-1]
            edges = self.edge_fn(current_node)
            current_node_neighbors = np.array([edge[1] for edge in edges])

            weights = self.weight_fn(edges)
            probability = np.piecewise(
                weights,
                [
                    current_node_neighbors == previous_node,
                    np.isin(current_node_neighbors, previous_node_neighbors),
                ],
                [lambda w: w / self.p, lambda w: w / 1, lambda w: w / self.q],
            )

            norm_probability = probability / sum(probability)
            selected = np.random.choice(current_node_neighbors, 1, p=norm_probability)[
                0
            ]
            walk.append(selected)

            previous_node_neighbors = current_node_neighbors
            previous_node = current_node

        walk = [str(w) for w in walk]
        return walk

    def do_walks(self, graph) -> None:
        """
        Doing a fixed number of truncated random walk from every node in the graph.

        Arg types:
            * **graph** *(NetworkX graph)* - The graph to run the random walks on.
        """
        self.walks = []
        self.graph = graph

        self.edge_fn = _get_edge_fn(graph)
        self.weight_fn = _get_weight_fn(graph)

        for node in tqdm(self.graph.nodes()):
            for _ in range(self.walk_number):
                walk_from_node = self.do_walk(node)
                self.walks.append(walk_from_node)


# ---------------------------------------------------------------------------
# Streaming walk corpus: memory-mapped walks for memory-bounded training
# ---------------------------------------------------------------------------

# The walk corpus stores node indices as 32-bit integers (graphs here have far
# fewer than 2^31 nodes) and pads every walk to ``walk_len + 1`` slots, so the
# whole corpus is two flat numpy files on disk that any number of worker
# processes can write into in place and gensim can stream back read-only.
_WALKS_DTYPE = np.int32


class WalkCorpus:
    """A re-iterable, memory-mapped walk corpus compatible with gensim.

    Wraps the two files written by :func:`parallel_random_walks_streaming` --
    a ``(n_walks, walk_len + 1)`` int32 array of node indices and an
    ``(n_walks,)`` int32 array of true walk lengths. Iterating yields each
    walk as a plain ``list`` of integer node indices trimmed to its length.

    The arrays live in memory-mapped files: they are page-cache resident and
    evictable by the OS, so the corpus costs essentially no *process* RAM no
    matter how many walks it holds -- which is what lets the DeepWalk /
    Node2Vec pipeline train on hundreds of millions of walks without the
    corpus itself blowing memory. The class is re-iterable (every ``__iter__``
    call opens a fresh pass over the same files), so gensim can run any number
    of epochs.

    The backing files are removed by :meth:`close`; an :mod:`atexit` hook
    calls it as a best-effort safety net so an abnormal exit does not leak
    them. Callers that finish with the corpus should :meth:`close` it (the
    DeepWalk model does, once the embeddings have been extracted).
    """

    def __init__(self, walks_path: str, lengths_path: str, n_walks: int,
                 max_len: int, labels=None, own_dir: str | None = None):
        self._walks_path = walks_path
        self._lengths_path = lengths_path
        self._n_walks = n_walks
        self._max_len = max_len
        # Directory created by ``mkdtemp`` for this corpus (if any): removed on
        # close so repeated runs do not litter the temp directory with empty
        # folders. ``None`` when the caller supplied ``out_dir`` (which we do
        # not own and must not remove).
        self._own_dir = own_dir
        # The graph nodes in CSR index order (``labels[i]`` is the node stored
        # as index ``i`` in the corpus). Kept for callers that want to map the
        # integer embeddings back to graph nodes.
        self.labels = labels
        self._walks = np.memmap(walks_path, dtype=_WALKS_DTYPE, mode="r",
                                shape=(n_walks, max_len))
        self._lengths = np.memmap(lengths_path, dtype=_WALKS_DTYPE, mode="r",
                                  shape=(n_walks,))
        self._closed = False
        atexit.register(self.close)

    def __len__(self) -> int:
        return self._n_walks

    def __iter__(self):
        walks = self._walks
        lengths = self._lengths
        n = self._n_walks

        def _gen():
            for i in range(n):
                length = int(lengths[i])
                yield walks[i, :length].tolist()

        return _gen()

    def close(self) -> None:
        """Release the mappings and delete the backing files (idempotent)."""
        if self._closed:
            return
        self._closed = True
        try:
            del self._walks
            del self._lengths
        except AttributeError:
            pass
        for path in (self._walks_path, self._lengths_path):
            try:
                os.unlink(path)
            except OSError:
                pass
        if self._own_dir is not None:
            try:
                os.rmdir(self._own_dir)
            except OSError:
                pass


def parallel_random_walks_streaming(graph, n_walks: int = 1, walk_len: int = 10,
                                    start_nodes=None, p: float = 1.0, q: float = 1.0,
                                    seed=None, workers=None, out_dir=None):
    """Run truncated random walks across processes, streaming them to disk.

    This is the memory-bounded counterpart of :func:`parallel_random_walks`
    for the DeepWalk / Node2Vec pipeline, where the walk corpus -- not the
    graph -- is what exhausts RAM on large datasets. The walks are written
    straight into two memory-mapped int32 files (node indices + true lengths)
    by the worker processes, so the corpus is never materialised as a list of
    Python lists in the parent or the workers: its resident cost is the OS
    page cache, which the kernel evicts under pressure.

    It returns a :class:`WalkCorpus` -- a re-iterable, gensim-compatible
    sequence of walks -- plus the ``{node: index}`` map that lets the caller
    translate the integer embeddings back to graph nodes. The walks themselves
    are **identical** to those of :func:`parallel_random_walks` for the same
    arguments: same per-node seeding (``(seed, node position)``), same
    neighbour order, same worker-count independence, same output order
    (``start_nodes`` order, ``n_walks`` per node). Only the *representation*
    differs -- integer indices in a memmap instead of label lists in memory.

    Every execution path writes to the files in place: the shared-memory fast
    path (workers read a CSR block and draw index walks), the legacy
    copy-on-write and pickled paths (workers draw label walks and translate
    them), and the in-process fallback. When the shared-memory block is
    unavailable the same :class:`RuntimeWarning` as
    :func:`parallel_random_walks` is emitted and the legacy paths take over --
    they still stream, they just may duplicate the *graph* in the workers.

    :param graph: a NetworkX graph (undirected, weighted or unweighted)
    :param n_walks: number of walks to sample from each start node
    :param walk_len: number of hops per walk; a walk stops early at a dead end
    :param start_nodes: optional iterable of start nodes; defaults to every node
    :param p: return parameter of the Node2Vec second-order walk
    :param q: in-out parameter of the Node2Vec second-order walk
    :param seed: optional integer seed; ``None`` leaves the order nondeterministic
    :param workers: number of worker processes (defaults as in
        :func:`parallel_random_walks`)
    :param out_dir: directory for the corpus files; defaults to a fresh
        :mod:`tempfile` directory. On systems whose temp directory is
        RAM-backed (``tmpfs``), point this at real disk so the corpus does not
        come back into memory.
    :return: ``(WalkCorpus, index_map)`` where ``index_map`` maps each graph
        node to the integer index stored for it in the corpus
    """
    if start_nodes is None:
        start_nodes = list(graph.nodes())
    start_nodes = list(start_nodes)

    if workers is not None and (
            isinstance(workers, bool) or not isinstance(workers, int) or workers < 1):
        raise ValueError(
            f"parallel_random_walks_streaming: workers must be a positive integer, "
            f"got {workers!r}")

    biased = p != 1.0 or q != 1.0
    n_walks_total = len(start_nodes) * n_walks
    max_len = walk_len + 1

    # The corpus stores CSR node indices; this is the same map the shared-memory
    # fast path builds internally (``labels`` in graph-node order), so the
    # legacy label-based workers can translate their walks into it.
    labels = list(graph.nodes())
    index_map = {node: i for i, node in enumerate(labels)}

    if out_dir is None:
        out_dir = tempfile.mkdtemp(prefix="frankgraph_walks_")
        own_dir = out_dir
    else:
        os.makedirs(out_dir, exist_ok=True)
        own_dir = None
    walks_path = os.path.join(out_dir, "walks.dat")
    lengths_path = os.path.join(out_dir, "lengths.dat")

    # Create the backing files at their final size; the workers (or this
    # process, for the in-process fallback) write into them in place.
    _create_walk_files(walks_path, lengths_path, n_walks_total, max_len)

    try:
        _dispatch_walks_streaming(
            graph, start_nodes, n_walks, walk_len, p, q, biased, seed,
            workers, walks_path, lengths_path, n_walks_total, max_len, index_map)
    except BaseException:
        _unlink_walk_files(walks_path, lengths_path)
        if own_dir is not None:
            try:
                os.rmdir(out_dir)
            except OSError:
                pass
        raise

    corpus = WalkCorpus(walks_path, lengths_path, n_walks_total, max_len,
                        labels, own_dir=own_dir)
    return corpus, index_map


def _create_walk_files(walks_path: str, lengths_path: str, n_walks: int, max_len: int):
    """Create the two corpus files at their final size (zero-filled)."""
    walks = np.memmap(walks_path, dtype=_WALKS_DTYPE, mode="w+",
                      shape=(n_walks, max_len))
    lengths = np.memmap(lengths_path, dtype=_WALKS_DTYPE, mode="w+", shape=(n_walks,))
    # Release the views so the workers can re-open the files without exporting
    # pointers that would make a later close() raise.
    del walks, lengths


def _unlink_walk_files(walks_path: str, lengths_path: str):
    for path in (walks_path, lengths_path):
        try:
            os.unlink(path)
        except OSError:
            pass


def _dispatch_walks_streaming(graph, start_nodes, n_walks, walk_len, p, q, biased,
                              seed, workers, walks_path, lengths_path,
                              n_walks_total, max_len, index_map):
    """Fan the walk generation out over whichever path is available.

    Mirrors the path selection of :func:`parallel_random_walks` (shared-memory
    fast path, then the legacy copy-on-write / pickled paths, then the
    in-process fallback); every path writes the walks into the corpus files in
    place rather than returning them.
    """
    global _SHARED_GRAPH, _SHARED_START_NODES, _SHARED_INDEX_MAP

    # Fast path: shared-memory CSR block, workers draw index walks directly.
    if (workers is None or workers >= 2) and len(start_nodes) >= 2:
        budget = workers if workers is not None else _shared_default_workers()
        if budget >= 2:
            shared = _try_shared_walk_block(graph, start_nodes, biased)
            if shared is not None:
                try:
                    _run_shared_walk_pool_streaming(
                        shared, start_nodes, n_walks, walk_len, p, q, biased,
                        seed, budget, walks_path, lengths_path,
                        n_walks_total, max_len)
                finally:
                    _close_and_unlink(shared["shm"])
                return

    # Legacy paths: without the shared block the graph may be duplicated in
    # every worker, so the default budget stays at a quarter of the cores.
    if workers is None:
        workers = _legacy_default_workers()

    if workers < 2 or len(start_nodes) < 2:
        _write_walks_in_process(
            graph, start_nodes, n_walks, walk_len, p, q, biased, seed,
            walks_path, lengths_path, n_walks_total, max_len, index_map)
        return

    import multiprocess  # lazy: keeps the module importable without the dependency

    n = len(start_nodes)
    chunk_size = max((n + workers - 1) // workers, 1)
    tasks = [
        (i * chunk_size, min((i + 1) * chunk_size, n), n_walks, walk_len,
         p, q, biased, seed, i * chunk_size,
         walks_path, lengths_path, n_walks_total, max_len)
        for i in range(workers)
    ]

    start_method = multiprocess.get_start_method(allow_none=True)
    if start_method == "fork" or start_method is None:
        # Copy-on-write: the graph, start nodes and index map are published as
        # parent-side globals that ``fork`` children inherit; task args carry
        # only the integer ranges and the corpus file paths.
        _SHARED_GRAPH = graph
        _SHARED_START_NODES = start_nodes
        _SHARED_INDEX_MAP = index_map
        worker = _cow_walk_worker_stream
    else:
        # Non-fork start method: children do not inherit the parent's address
        # space, so the graph, start nodes and index map ship inside the
        # (pickled) task args instead.
        _SHARED_GRAPH = None
        _SHARED_START_NODES = None
        _SHARED_INDEX_MAP = None
        tasks = [(graph, start_nodes, index_map, *task) for task in tasks]
        worker = _pickled_walk_worker_stream

    with multiprocess.Pool(workers) as pool:
        counts = list(
            tqdm(pool.map(worker, tasks), total=len(tasks),
                 desc="running random walks (parallel, streaming)"))

    # Drop the shared references so the graph can be garbage-collected after
    # the pool is torn down.
    _SHARED_GRAPH = None
    _SHARED_START_NODES = None
    _SHARED_INDEX_MAP = None

    total = sum(counts)
    if total != n_walks_total:
        raise RuntimeError(
            f"parallel_random_walks_streaming: workers wrote {total} walks, "
            f"expected {n_walks_total}")


def _run_shared_walk_pool_streaming(shared, start_nodes, n_walks, walk_len, p, q,
                                    biased, seed, workers, walks_path, lengths_path,
                                    n_walks_total, max_len):
    """Fan the walks out over a pool whose workers write the corpus in place."""
    import multiprocess  # lazy: keeps the module importable without the dep

    n = len(start_nodes)
    chunk_size = max((n + workers - 1) // workers, 1)
    tasks = [
        (shared["name"], shared["n_nodes"], n, biased,
         i * chunk_size, min((i + 1) * chunk_size, n),
         n_walks, walk_len, p, q, seed,
         walks_path, lengths_path, n_walks_total, max_len)
        for i in range(workers)
    ]

    with multiprocess.Pool(workers) as pool:
        counts = list(
            tqdm(pool.map(_shm_walk_worker_stream, tasks), total=len(tasks),
                 desc="running random walks (parallel, streaming)"))

    total = sum(counts)
    if total != n_walks_total:
        raise RuntimeError(
            f"parallel_random_walks_streaming: workers wrote {total} walks, "
            f"expected {n_walks_total}")


def _open_walk_files_for_write(walks_path: str, lengths_path: str,
                               n_walks_total: int, max_len: int):
    """Open the corpus files for in-place writing by a worker / this process."""
    walks = np.memmap(walks_path, dtype=_WALKS_DTYPE, mode="r+",
                      shape=(n_walks_total, max_len))
    lengths = np.memmap(lengths_path, dtype=_WALKS_DTYPE, mode="r+",
                        shape=(n_walks_total,))
    return walks, lengths


def _shm_walk_worker_stream(task):
    """Shared-memory streaming worker: draw index walks, write them in place.

    Twin of :func:`_shm_walk_worker` that writes each walk into the memory-
    mapped corpus (row ``pos * n_walks + j``) instead of returning it, so the
    walks never cross the IPC boundary. Returns the number of walks written.
    """
    (name, n_nodes, n_starts, biased, start, end,
     n_walks, walk_len, p, q, seed,
     walks_path, lengths_path, n_walks_total, max_len) = task
    from multiprocessing import shared_memory
    shm = shared_memory.SharedMemory(name=name)
    indptr = indices = weights = starts = None
    walks = lengths = None
    try:
        indptr = np.frombuffer(shm.buf, dtype=np.int64, count=n_nodes + 1)
        n_edges = int(indptr[n_nodes])
        off_indices = (n_nodes + 1) * 8
        off_weights = off_indices + n_edges * 8
        off_starts = off_weights + (n_edges * 8 if biased else 0)
        indices = np.frombuffer(
            shm.buf[off_indices:off_indices + n_edges * 8], dtype=np.int64)
        weights = (np.frombuffer(
            shm.buf[off_weights:off_weights + n_edges * 8], dtype=np.float64)
                   if biased else None)
        starts = np.frombuffer(
            shm.buf[off_starts:off_starts + n_starts * 8], dtype=np.int64)

        walks, lengths = _open_walk_files_for_write(
            walks_path, lengths_path, n_walks_total, max_len)

        count = 0
        row = start * n_walks
        for pos in range(start, end):
            rng = _node_rng(seed, pos)
            node = int(starts[pos])
            for _ in range(n_walks):
                walk = _do_walk_shared(indptr, indices, weights, node,
                                       walk_len, biased, p, q, rng)
                length = len(walk)
                walks[row, :length] = walk
                lengths[row] = length
                row += 1
                count += 1
        walks.flush()
        lengths.flush()
        return count
    finally:
        indptr = indices = weights = starts = None
        walks = lengths = None
        shm.close()


def _cow_walk_worker_stream(task):
    """Copy-on-write streaming worker: draw label walks, translate, write.

    Reads the graph, start nodes and index map from the parent-side globals
    ``_SHARED_GRAPH`` / ``_SHARED_START_NODES`` / ``_SHARED_INDEX_MAP``
    (inherited by ``fork`` children copy-on-write) and writes each walk into
    the memory-mapped corpus. Returns the number of walks written.
    """
    (start, end, n_walks, walk_len, p, q, biased, seed, offset,
     walks_path, lengths_path, n_walks_total, max_len) = task
    nodes = _SHARED_START_NODES[start:end]
    index_map = _SHARED_INDEX_MAP
    walks, lengths = _open_walk_files_for_write(
        walks_path, lengths_path, n_walks_total, max_len)
    count = 0
    row = start * n_walks
    for local, node in enumerate(nodes):
        rng = _node_rng(seed, offset + local)
        for _ in range(n_walks):
            walk = _do_walk(_SHARED_GRAPH, node, walk_len, p, q, biased, rng)
            length = len(walk)
            walks[row, :length] = [index_map[x] for x in walk]
            lengths[row] = length
            row += 1
            count += 1
    walks.flush()
    lengths.flush()
    return count


def _pickled_walk_worker_stream(task):
    """Pickled-argument streaming worker for non-``fork`` start methods.

    The graph, start nodes and index map arrive inside the task tuple instead
    of via the shared globals; the walks are written into the memory-mapped
    corpus. Returns the number of walks written.
    """
    (graph, start_nodes, index_map, start, end, n_walks, walk_len,
     p, q, biased, seed, offset,
     walks_path, lengths_path, n_walks_total, max_len) = task
    nodes = start_nodes[start:end]
    walks, lengths = _open_walk_files_for_write(
        walks_path, lengths_path, n_walks_total, max_len)
    count = 0
    row = start * n_walks
    for local, node in enumerate(nodes):
        rng = _node_rng(seed, offset + local)
        for _ in range(n_walks):
            walk = _do_walk(graph, node, walk_len, p, q, biased, rng)
            length = len(walk)
            walks[row, :length] = [index_map[x] for x in walk]
            lengths[row] = length
            row += 1
            count += 1
    walks.flush()
    lengths.flush()
    return count


def _write_walks_in_process(graph, start_nodes, n_walks, walk_len, p, q, biased,
                            seed, walks_path, lengths_path, n_walks_total,
                            max_len, index_map):
    """In-process streaming fallback (fewer than two workers / start nodes).

    Draws the walks with the same per-node-seeded loop as
    :func:`_walks_for_nodes` and writes them straight into the corpus, so even
    the sequential fallback never materialises the walk list.
    """
    walks, lengths = _open_walk_files_for_write(
        walks_path, lengths_path, n_walks_total, max_len)
    row = 0
    for pos, node in enumerate(start_nodes):
        rng = _node_rng(seed, pos)
        for _ in range(n_walks):
            walk = _do_walk(graph, node, walk_len, p, q, biased, rng)
            length = len(walk)
            walks[row, :length] = [index_map[x] for x in walk]
            lengths[row] = length
            row += 1
    walks.flush()
    lengths.flush()