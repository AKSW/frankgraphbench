"""Parity checks for the shared-memory walker fast path and the streaming corpus.

Run with::

    python3 -m framework.recommender.utils.test_walker_parity

from the repository root, or directly -- the file bootstraps ``sys.path``
when executed as a plain script.

The checks assert that ``parallel_random_walks`` -- whichever path it takes --
produces walks identical to the in-process sequential core for the same seed,
independent of the worker count, that the shared-memory fast path is the one
actually used on this platform, and that unsupported graphs degrade to the
legacy paths with a ``RuntimeWarning``.

The streaming checks assert the same guarantees for
``parallel_random_walks_streaming``: its memory-mapped :class:`WalkCorpus`
maps back (through the graph's node order) to exactly the walks of the list
API, for any worker count and reproducibly for a fixed seed, and that
``WalkCorpus.close`` removes the backing files.
"""

import sys
import warnings
from pathlib import Path

import networkx as nx
import numpy as np

if __package__ in (None, ""):
    # Executed as a plain script: put ``src`` on the path so the package
    # imports without an editable install.
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from framework.dataloader.graph.graph import Graph
from framework.dataloader.graph.node import ItemNode, UserNode
from framework.recommender.utils.walker import (
    parallel_random_walks,
    parallel_random_walks_streaming,
)


def _random_graph(n_connected=36, weighted=False, seed=7):
    """A small random undirected graph plus two isolated (dead-end) nodes."""
    rng = np.random.default_rng(seed)
    G = nx.Graph()
    G.add_nodes_from(range(n_connected))
    G.add_nodes_from([n_connected, n_connected + 1])  # isolated: dead ends
    seen = set()
    target = 2 * n_connected
    while len(seen) < target:
        u, v = (int(x) for x in rng.integers(0, n_connected, size=2))
        if u == v:
            continue
        key = (min(u, v), max(u, v))
        if key in seen:
            continue
        seen.add(key)
        if weighted:
            G.add_edge(u, v, weight=float(rng.uniform(0.5, 2.0)))
        else:
            G.add_edge(u, v)
    # A couple of self-loops: ``degree`` counts them twice while
    # ``neighbors`` yields them once, so the CSR must follow ``neighbors``.
    G.add_edge(0, 0)
    G.add_edge(5, 5)
    return G


def _string_labelled(G):
    """The same structure with string labels (exercises non-int node ids)."""
    H = nx.Graph()
    H.add_nodes_from([f"n{u}" for u in G.nodes()])
    for u, v in G.edges():
        H.add_edge(f"n{u}", f"n{v}")
    return H


def _framework_graph(n_users=12, n_items=18, seed=3):
    """A framework ``Graph`` with ``UserNode``/``ItemNode`` rating edges.

    This is the CoLaKG shape: node *objects* as labels, walks started from a
    subset of the nodes.
    """
    rng = np.random.default_rng(seed)
    G = Graph()
    users = [UserNode(f"u{i}") for i in range(n_users)]
    items = [ItemNode(f"i{i}") for i in range(n_items)]
    for u in users:
        G.add_node(u)
        for j in rng.choice(n_items, size=3, replace=False):
            G.add_edge(u, items[int(j)], rating=1)
    for it in items:
        G.add_node(it)
    return G, users


def _degradations(caught):
    return [w for w in caught if w.category is RuntimeWarning]


def _check_parity(name, G, start_nodes, **kwargs):
    """``parallel_random_walks`` must equal the sequential core, any worker count."""
    # Parity is only defined for a seeded run: with ``seed=None`` the walks
    # are nondeterministic by design.
    kwargs = {"seed": 42, **kwargs}
    sequential = parallel_random_walks(G, start_nodes=start_nodes,
                                       workers=1, **kwargs)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        shared = parallel_random_walks(G, start_nodes=start_nodes,
                                       workers=None, **kwargs)
        multi = parallel_random_walks(G, start_nodes=start_nodes,
                                      workers=3, **kwargs)
    degraded = _degradations(caught)
    assert not degraded, (
        f"{name}: the shared-memory fast path degraded on this platform: "
        f"{degraded[0].message}")

    assert shared == sequential, f"{name}: shared path != sequential core"
    assert multi == sequential, f"{name}: 3 workers != sequential core"
    # Determinism: the same seed reproduces the same walks.
    again = parallel_random_walks(G, start_nodes=start_nodes,
                                  workers=None, **kwargs)
    assert again == shared, f"{name}: not reproducible for the same seed"
    # Every walk starts at its start node and respects the walk length.
    walk_len = kwargs.get("walk_len", 10)
    n_walks = kwargs.get("n_walks", 1)
    assert len(shared) == len(start_nodes) * n_walks
    for i, walk in enumerate(shared):
        assert walk[0] == start_nodes[i // n_walks], f"{name}: bad start node"
        assert 1 <= len(walk) <= walk_len + 1, f"{name}: bad walk length"
    print(f"  ok: {name}")


def _check_directed_fallback():
    """A DiGraph cannot use the fast path: warn and degrade, same result."""
    G = nx.DiGraph()
    G.add_edges_from([(0, 1), (1, 2), (2, 0), (0, 3)])
    G.add_node(4)  # isolated: dead end
    start_nodes = [0, 1, 2, 3, 4]
    sequential = parallel_random_walks(G, start_nodes=start_nodes,
                                       seed=42, workers=1)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        par = parallel_random_walks(G, start_nodes=start_nodes,
                                    seed=42, workers=None)
    assert _degradations(caught), "expected a RuntimeWarning for a DiGraph"
    assert par == sequential, "directed fallback != sequential core"
    print("  ok: directed graph degrades with a warning")


def _check_workers_validation():
    for bad in (0, -1, True, 2.5, "4"):
        try:
            parallel_random_walks(_random_graph(), workers=bad)
        except ValueError:
            pass
        else:
            raise AssertionError(f"workers={bad!r} was not rejected")
    print("  ok: invalid worker counts are rejected")


def _materialize(corpus, labels):
    """Map a streamed corpus back to label walks (indices -> graph nodes)."""
    return [[labels[i] for i in walk] for walk in corpus]


def _check_streaming_parity(name, G, start_nodes, **kwargs):
    """``parallel_random_walks_streaming`` must equal the list API exactly.

    The corpus stores integer node indices; mapping them back through the
    graph's node order must reproduce the label walks of
    :func:`parallel_random_walks` for the same seed and any worker count, and
    :meth:`WalkCorpus.close` must remove the backing files.
    """
    import os

    kwargs = {"seed": 42, **kwargs}
    walk_len = kwargs.get("walk_len", 10)
    n_walks = kwargs.get("n_walks", 1)

    sequential = parallel_random_walks(G, start_nodes=start_nodes,
                                       workers=1, **kwargs)
    labels = list(G.nodes())

    corpus, index_map = parallel_random_walks_streaming(
        G, start_nodes=start_nodes, workers=None, **kwargs)
    paths = (corpus._walks_path, corpus._lengths_path)
    try:
        streamed = _materialize(corpus, labels)
        assert len(streamed) == len(start_nodes) * n_walks, \
            f"{name}: streaming walk count mismatch"
        for i, walk in enumerate(streamed):
            assert walk[0] == start_nodes[i // n_walks], f"{name}: bad start node"
            assert 1 <= len(walk) <= walk_len + 1, f"{name}: bad walk length"
    finally:
        corpus.close()

    assert streamed == sequential, f"{name}: streaming != sequential core"
    for path in paths:
        assert not os.path.exists(path), f"{name}: corpus file {path} survived close()"

    # Worker-count independence and reproducibility, same as the list API.
    corpus3, _ = parallel_random_walks_streaming(
        G, start_nodes=start_nodes, workers=3, **kwargs)
    try:
        streamed3 = _materialize(corpus3, labels)
    finally:
        corpus3.close()
    assert streamed3 == sequential, f"{name}: 3-worker streaming != sequential core"

    corpus_again, _ = parallel_random_walks_streaming(
        G, start_nodes=start_nodes, workers=None, **kwargs)
    try:
        streamed_again = _materialize(corpus_again, labels)
    finally:
        corpus_again.close()
    assert streamed_again == streamed, f"{name}: streaming not reproducible for the same seed"
    print(f"  ok: {name} (streaming)")


def _check_streaming_directed_fallback():
    """A DiGraph degrades the streaming fast path too: warn, same result."""
    G = nx.DiGraph()
    G.add_edges_from([(0, 1), (1, 2), (2, 0), (0, 3)])
    G.add_node(4)  # isolated: dead end
    start_nodes = [0, 1, 2, 3, 4]
    sequential = parallel_random_walks(G, start_nodes=start_nodes,
                                       seed=42, workers=1)
    labels = list(G.nodes())
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        corpus, _ = parallel_random_walks_streaming(
            G, start_nodes=start_nodes, seed=42, workers=None)
    try:
        streamed = _materialize(corpus, labels)
    finally:
        corpus.close()
    assert _degradations(caught), "expected a RuntimeWarning for a DiGraph"
    assert streamed == sequential, "directed streaming fallback != sequential core"
    print("  ok: directed graph degrades with a warning (streaming)")


def _check_streaming_workers_validation():
    for bad in (0, -1, True, 2.5, "4"):
        try:
            parallel_random_walks_streaming(_random_graph(), workers=bad)
        except ValueError:
            pass
        else:
            raise AssertionError(f"workers={bad!r} was not rejected")
    print("  ok: invalid worker counts are rejected (streaming)")


def main():
    print("walker parity checks")
    base = _random_graph()
    _check_parity("first-order, unweighted", base, list(base.nodes()),
                  n_walks=2, walk_len=6)
    _check_parity("first-order, subset of start nodes", base,
                  list(base.nodes())[:7], n_walks=3, walk_len=10)
    _check_parity("biased (p=0.7, q=1.4), unweighted", base,
                  list(base.nodes()), n_walks=2, walk_len=6, p=0.7, q=1.4)
    weighted = _random_graph(weighted=True)
    _check_parity("first-order, weighted (weights ignored)", weighted,
                  list(weighted.nodes()), n_walks=2, walk_len=6)
    _check_parity("string labels", _string_labelled(base),
                  [f"n{u}" for u in base.nodes()], n_walks=2, walk_len=6)
    fw, users = _framework_graph()
    _check_parity("framework Graph with Node objects (CoLaKG shape)", fw,
                  users, n_walks=1, walk_len=5)
    _check_directed_fallback()
    _check_workers_validation()

    print("streaming walker parity checks")
    _check_streaming_parity("first-order, unweighted", base, list(base.nodes()),
                            n_walks=2, walk_len=6)
    _check_streaming_parity("first-order, subset of start nodes", base,
                            list(base.nodes())[:7], n_walks=3, walk_len=10)
    _check_streaming_parity("biased (p=0.7, q=1.4), unweighted", base,
                            list(base.nodes()), n_walks=2, walk_len=6, p=0.7, q=1.4)
    _check_streaming_parity("string labels", _string_labelled(base),
                            [f"n{u}" for u in base.nodes()], n_walks=2, walk_len=6)
    _check_streaming_parity("framework Graph with Node objects (CoLaKG shape)", fw,
                            users, n_walks=1, walk_len=5)
    _check_streaming_directed_fallback()
    _check_streaming_workers_validation()
    print("all walker parity checks passed")


if __name__ == "__main__":
    main()