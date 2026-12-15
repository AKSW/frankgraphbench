"""Parity checks for the incremental k-fold EdgeSplitter.

Run with::

    python3 -m framework.dataloader.edge_splitter.test_edge_splitter

from the repository root, or directly -- the file bootstraps ``sys.path``
when executed as a plain script.

The k-fold loop used to restore a whole ``deepcopy`` of the graph after every
fold; it now puts the removed edges back incrementally. The checks below
assert that the two strategies agree on the *edge sets* produced per fold (the
neighbour ordering differs for folds after the first -- see
``EdgeSplitter._restore_removed`` -- so the comparison is over edge sets, not
graph identity or walk output), that every rating edge is held out exactly
once, and that the graph is fully restored once the generator is exhausted.
"""

import sys
from collections import defaultdict
from copy import deepcopy
from pathlib import Path

import numpy as np

if __package__ in (None, ""):
    # Executed as a plain script: put ``src`` on the path so the package
    # imports without an editable install.
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from framework.dataloader.graph.graph import Graph
from framework.dataloader.graph.node import ItemNode, UserNode
from framework.dataloader.edge_splitter.edge_splitter import EdgeSplitter


def _build_graph(n_users: int = 12, n_items: int = 10, seed: int = 0) -> Graph:
    """A small dense rating graph with deterministic edges.

    Every user gets at least 5 ratings so the user-level k-fold (which splits
    each user's items) never sees fewer samples than ``k`` -- the same
    precondition the real pipeline enforces via k-core filtering before a
    k-fold split.
    """
    rng = np.random.default_rng(seed)
    G = Graph()
    users = [UserNode(f"u{i}") for i in range(n_users)]
    items = [ItemNode(f"i{i}") for i in range(n_items)]
    for u in users:
        G.add_node(u)
    for it in items:
        G.add_node(it)
    for u in users:
        n_ratings = int(rng.integers(5, 9))
        chosen = rng.choice(n_items, size=n_ratings, replace=False)
        for c in chosen:
            G.add_edge(u, items[int(c)], type="rated", rating=float(rng.integers(1, 6)))
    return G


def _rating_edge_set(G: Graph):
    return frozenset((u, v) for u, v in G.get_rating_edges())


def _old_kfold_reference(G: Graph, k: int, level: str, seed: int = 42):
    """The pre-incremental k-fold loop, reproduced verbatim as a reference.

    Returns a list of ``(G_train_edge_set, ratings_dict)`` per fold.
    """
    splitter = EdgeSplitter.__new__(EdgeSplitter)
    splitter.G = deepcopy(G)
    splitter.random_state = seed
    import random
    random.seed(seed)
    np.random.seed(seed)

    from sklearn.model_selection import KFold

    folds = []
    G_Copy = deepcopy(splitter.G)
    if level == "global":
        ratings = np.array(list(splitter.G.get_rating_edges()))
        np.random.shuffle(ratings)
        kfold = KFold(n_splits=k)
        for _, test_index in kfold.split(ratings):
            test = ratings[test_index]
            r = defaultdict(list)
            for (u, v) in test:
                data = splitter.G.get_edge_data(u, v)
                splitter.G.remove_edge(u, v)
                r[u].append((v, data["rating"]))
            folds.append((_rating_edge_set(splitter.G), dict(r)))
            splitter.G = deepcopy(G_Copy)
    elif level == "user":
        kfold_users, ratings_per_user = [], []
        for user, items in splitter.G.rating_edges.items():
            items = np.array(list(items))
            np.random.shuffle(items)
            kf = KFold(n_splits=k).split(items)
            kfold_users.append(kf)
            ratings_per_user.append(np.array([(user, item) for item in items]))
        for _ in range(k):
            test = []
            for idx, kf in enumerate(kfold_users):
                _, test_index = next(kf)
                test += ratings_per_user[idx][test_index].tolist()
            test = np.array(test)
            r = defaultdict(list)
            for (u, v) in test:
                data = splitter.G.get_edge_data(u, v)
                splitter.G.remove_edge(u, v)
                r[u].append((v, data["rating"]))
            folds.append((_rating_edge_set(splitter.G), dict(r)))
            splitter.G = deepcopy(G_Copy)
    return folds


def _new_kfold(G: Graph, k: int, level: str, seed: int = 42):
    splitter = EdgeSplitter(G, seed=seed)
    folds = []
    for G_train, ratings in splitter.split(method="k_fold", k=k, level=level):
        folds.append((_rating_edge_set(G_train), dict(ratings)))
    return folds, splitter


def _check_kfold_parity(name: str, G: Graph, k: int, level: str):
    original = _rating_edge_set(G)
    expected = _old_kfold_reference(G, k, level)
    actual, splitter = _new_kfold(G, k, level)

    assert len(actual) == len(expected) == k, f"{name}: fold count mismatch"
    for i, (exp, act) in enumerate(zip(expected, actual)):
        assert exp[0] == act[0], f"{name}: fold {i} train edge set differs"
        assert exp[1] == act[1], f"{name}: fold {i} ratings differ"

    # Every rating edge is held out exactly once across the folds.
    held = defaultdict(int)
    for _, ratings in actual:
        for u, pairs in ratings.items():
            for v, _ in pairs:
                held[(u, v)] += 1
    assert all(c == 1 for c in held.values()), f"{name}: an edge is held out != once"
    assert set(held) == original, f"{name}: held-out edges != all rating edges"

    # The graph is fully restored after the generator is exhausted.
    assert _rating_edge_set(splitter.G) == original, f"{name}: graph not restored"
    print(f"  ok: {name}")


def _check_random_by_ratio(G: Graph):
    original = _rating_edge_set(G)
    splitter = EdgeSplitter(G, seed=42)
    p = 0.3
    G_train, ratings = next(splitter.split(method="random_by_ratio", p=p, level="global"))
    train_set = _rating_edge_set(G_train)
    held = set()
    for u, pairs in ratings.items():
        for v, _ in pairs:
            held.add((u, v))
    # train + held == original, and they are disjoint.
    assert train_set | held == original, "random_by_ratio: train+held != original"
    assert not (train_set & held), "random_by_ratio: train and held overlap"
    assert len(held) == int(np.ceil(len(original) * p)), "random_by_ratio: wrong held count"
    print("  ok: random_by_ratio global")


def main():
    print("edge splitter parity checks")
    G = _build_graph()
    _check_kfold_parity("k_fold global", G, k=3, level="global")
    _check_kfold_parity("k_fold user", G, k=4, level="user")
    _check_random_by_ratio(G)
    print("all edge splitter parity checks passed")


if __name__ == "__main__":
    main()