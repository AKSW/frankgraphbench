from itertools import islice

from tqdm import tqdm

from ..graph.graph import Graph

# Parent-side global used by the copy-on-write fast path of
# :func:`filter_kcore`. On ``fork`` start methods the worker processes
# inherit the graph through this global without copying it (the same pattern
# used by ``parallel_random_walks`` in the recommender utils).
_SHARED_KCORE_GRAPH = None


def apply_method(G, **info):
    method2fun = {
        'binarize': binarize,
        'filter_kcore': filter_kcore,
        'none': none
    }

    try:
        f = method2fun[info['method']]
        f(G, **info.get('parameters', {}))
    except KeyError:
        raise KeyError(f'Preprocessing method {info["method"]} is not implemented.')

def none(G: Graph, **kwargs):
    """No-op pre-processing method: applies nothing to the graph.

    Useful as an explicit placeholder when the ``preprocess`` directive is
    kept in the configuration but pre-processing should be skipped. Takes no
    parameters; any extra keyword arguments are ignored.
    """

def binarize(G: Graph, threshold: int):
    desc='Binarizing user rating'
    for (user, item) in tqdm(list(G.get_rating_edges()), desc=desc):
        edge_data = G.get_edge_data(user,item)
        
        bin_rate = 0 # negative
        if edge_data['rating'] >= threshold:
            bin_rate = 1

        G[user][item]['rating'] = bin_rate

def filter_kcore(G: Graph, k: int, target: str, iterations: int = 1, n_workers: int | None = None):
    """Filter the graph by k-core, removing target nodes with fewer than ``k``
    rating edges.

    Each filtering pass scans the target-side adjacency and removes the nodes
    below ``k``; passes repeat up to ``iterations`` times, stopping early when
    a pass removes nothing. The scan of a pass is fanned out over ``n_workers``
    processes when that can pay off (see :func:`_filter_kcore_parallel`); the
    graph is shared with the workers copy-on-write and never duplicated, and
    the resulting graph is identical for any worker count.

    :param G: the graph to filter (modified in place)
    :param k: minimum number of rating edges a target node must have to be kept
    :param target: which node type to filter, ``"user"`` or ``"item"``
    :param iterations: maximum number of filtering passes
    :param n_workers: number of worker processes for the degree scan; ``None``
        (the default) resolves to a quarter of the available CPU cores. Values
        below 2 -- or any non-``fork`` platform -- run the scan in the main
        process instead.
    """
    if target not in ('user', 'item'):
        raise ValueError(f'filter_kcore: target must be "user" or "item", got {target!r}')

    workers = _resolve_n_workers(n_workers)
    adjacency = G.rating_edges if target == 'user' else G.rating_item2users
    # Parallelise only when it can pay off: at least two workers, at least two
    # target nodes, and a fork-capable platform. Non-fork platforms fall back
    # to the sequential scan rather than pickling the graph into the workers
    # (which would duplicate it in every child process).
    parallel = workers >= 2 and len(adjacency) >= 2 and _fork_available()

    print(f'K-core filtering (target={target}), where core={k} and {iterations} it.')
    if parallel:
        print(f'Running the degree scan with {workers} worker processes.')
        _filter_kcore_parallel(G, k, target, iterations, workers)
    else:
        _filter_kcore_sequential(G, k, target, iterations)

def _resolve_n_workers(n_workers):
    """Resolve the optional ``n_workers`` configuration value.

    ``None`` (the default) resolves to a quarter of the available CPU cores,
    the same convention used by ``parallel_random_walks``.
    """
    if n_workers is None:
        import multiprocess  # lazy: keeps the module importable without the dep
        return multiprocess.cpu_count() // 4
    if isinstance(n_workers, bool) or not isinstance(n_workers, int) or n_workers < 1:
        raise ValueError(f'filter_kcore: n_workers must be a positive integer, got {n_workers!r}')
    return n_workers

def _fork_available():
    """Whether worker processes can inherit the graph copy-on-write.

    ``None`` means the platform default start method, which is ``fork`` on
    Linux -- the same assumption ``parallel_random_walks`` makes.
    """
    import multiprocess
    start_method = multiprocess.get_start_method(allow_none=True)
    return start_method == 'fork' or start_method is None

def _filter_kcore_sequential(G: Graph, k: int, target: str, iterations: int):
    """Sequential k-core filtering: one pass at a time in the main process."""
    for it in range(iterations):
        desc = f'K-core filtering {it+1} iteration over edges from each {target}'

        data = None
        if target == 'user':
            data = G.rating_edges.copy()
        elif target == 'item':
            data = G.rating_item2users.copy()

        n_total = len(list(data.keys()))

        count = 0
        for (u, vs) in tqdm(data.items(), total=n_total, desc=desc):
            if len(vs) < k:
                G.remove_node(u)
                count += 1
        if count == 0:
            break

def _filter_kcore_parallel(G: Graph, k: int, target: str, iterations: int, workers: int):
    """Parallel k-core filtering.

    Each pass fans the degree scan out over ``workers`` processes: the graph
    is published through the parent-side ``_SHARED_KCORE_GRAPH`` global and
    inherited by the ``fork`` children copy-on-write (never pickled or
    copied), the task args carry only integer ranges, and the workers return
    just the (small) list of target nodes below ``k``. The removals are then
    applied in the parent with :meth:`Graph.remove_nodes`.

    The k-core is unique and order-independent, and for a fixed ``target``
    removing a node never changes the degree of another node of the same
    type, so the batched pass removes exactly the same nodes as the sequential
    scan: the resulting graph is identical for any worker count.
    """
    import multiprocess

    global _SHARED_KCORE_GRAPH
    _SHARED_KCORE_GRAPH = G
    try:
        for it in range(iterations):
            adjacency = G.rating_edges if target == 'user' else G.rating_item2users
            n_total = len(adjacency)
            if n_total < 2:
                break
            # Cap the worker count at the number of target nodes so no
            # process is left with an empty task.
            n_chunks = min(workers, n_total)
            chunk_size = (n_total + n_chunks - 1) // n_chunks
            tasks = [
                (i * chunk_size, min((i + 1) * chunk_size, n_total), k, target)
                for i in range(n_chunks)
            ]
            desc = f'K-core filtering {it+1} iteration over edges from each {target} (parallel)'
            # A fresh pool per pass: the workers are forked from the graph as
            # it stands *now*, so a later pass can never act on nodes an
            # earlier pass already removed. (A single pool forked up front
            # would serve the stale copy-on-write views of the graph at fork
            # time to every subsequent pass.)
            with multiprocess.Pool(n_chunks) as pool:
                chunks = list(tqdm(pool.map(_cow_kcore_worker, tasks), total=len(tasks), desc=desc))

            to_remove = [node for chunk in chunks for node in chunk]
            if not to_remove:
                break
            G.remove_nodes(to_remove)
    finally:
        # Drop the shared reference so the graph can be garbage-collected
        # after the pool is torn down.
        _SHARED_KCORE_GRAPH = None

def _cow_kcore_worker(task):
    """Copy-on-write worker body for :func:`filter_kcore`.

    Reads the graph from the parent-side ``_SHARED_KCORE_GRAPH`` global
    (inherited by ``fork`` children copy-on-write); the task only carries the
    integer range, ``k`` and the target type. This is read-only: the worker
    returns the target nodes of its slice whose rating degree is below ``k``.
    """
    start, end, k, target = task
    G = _SHARED_KCORE_GRAPH
    if target == 'user':
        adjacency = G.rating_edges
    else:
        adjacency = G.rating_item2users
    return [node for node, vs in islice(adjacency.items(), start, end) if len(vs) < k]