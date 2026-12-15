import sys
from collections import defaultdict

import networkx as nx
import pandas as pd
from tqdm import tqdm

from ...utils import get_optional_argument
from .node import *

"""
    Class wrapper on the top of a nx.Graph
"""


class Graph(nx.Graph):

    def __init__(self):
        super().__init__()
        self.datatype_separator = "::"
        self.item_nodes = set()
        self.user_nodes = set()
        self.rating_edges = defaultdict(set)  # { user: Set([items]) }
        # { item: Set([users]) } -- built lazily on first access (see the
        # ``rating_item2users`` property): the mirror duplicates the rating
        # adjacency that networkx already holds, so materialising it eagerly
        # wastes hundreds of MiB on large graphs that never query it (e.g.
        # user-target k-core filtering never touches the item side).
        self._rating_item2users = None

    @property
    def rating_item2users(self):
        """The item -> users mirror of the rating adjacency, built lazily.

        The mirror is derived from :attr:`rating_edges` on first access and
        cached; every mutation path (:meth:`add_edge`, :meth:`remove_edge`,
        :meth:`remove_node`, :meth:`remove_nodes`) keeps the cached mirror in
        sync, so the two views never diverge. Assignments (e.g. the copies
        made by :meth:`convert_node_labels_to_integer`) go through the setter.
        """
        inv = self._rating_item2users
        if inv is None:
            inv = defaultdict(set)
            for user, items in self.rating_edges.items():
                for item in items:
                    inv[item].add(user)
            self._rating_item2users = inv
        return inv

    @rating_item2users.setter
    def rating_item2users(self, value):
        self._rating_item2users = value

    def build(self, name, item, user, ratings, enrich=None, social=None):
        # Adding item, user and properties nodes
        self.name = name
        self._add_item_info(item, enrich)
        self._add_user_info(user)
        self._add_ratings(ratings)
        if social is not None:
            self._add_social_links(social)

    def info(self):
        n_nodes = self.number_of_nodes()
        n_edges = self.number_of_edges()
        message = (
            f"{self.name} graph with a total of {n_nodes} nodes and {n_edges} edges"
        )
        message += f" ({len(self.user_nodes)} users, {len(self.item_nodes)} items and {len(list(self.get_rating_edges()))} ratings)"
        return message

    def get_item_nodes(self) -> set[ItemNode]:
        return self.item_nodes

    def get_user_nodes(self) -> set[UserNode]:
        return self.user_nodes

    def get_rating_edges(self) -> tuple[UserNode, ItemNode]: # type: ignore
        for user, items in self.rating_edges.items():
            for item in items:
                yield (user, item)

    def get_user_property_edges(self) -> tuple[UserNode, PropertyNode]: # type: ignore
        for node, edge in self.edges():
            if isinstance(node, UserNode) and isinstance(edge, PropertyNode):
                yield (node, edge)
            elif isinstance(node, PropertyNode) and isinstance(edge, UserNode):
                yield (edge, node)

    def get_item_property_edges(self) -> tuple[ItemNode, PropertyNode]: # type: ignore
        for node, edge in self.edges():
            if isinstance(node, ItemNode) and isinstance(edge, PropertyNode):
                yield (node, edge)
            elif isinstance(node, PropertyNode) and isinstance(edge, ItemNode):
                yield (edge, node)

    def get_ratings_with_labels(self):
        ratings = defaultdict(list)
        for u, v in list(self.get_rating_edges()):
            data = self.get_edge_data(u, v)
            ratings[u].append((v, data["rating"]))

        return ratings

    def get_all_triples(self, return_type='str'):
        # ratings triples
        ratings_triples = self.get_ratings_triples(return_type=return_type)
        # user property triples
        user_property_triples = self.get_user_property_triples(return_type=return_type)
        # item property triples
        item_property_triples = self.get_item_property_triples(return_type=return_type)

        return pd.concat([ratings_triples, user_property_triples, item_property_triples])

    def get_ratings_triples(self, return_type='str'):
        if return_type == "int":
            triples_return = self._get_ratings_triples_int()
            return pd.DataFrame(triples_return)
        else:
            triples_return = self._get_ratings_triples(return_type)
            return pd.DataFrame(triples_return)
    
    def get_user_property_triples(self, return_type='str'):
        if return_type == "int":
            triples_return = self._get_user_property_triples_int()
            return pd.DataFrame(triples_return)
        else:
            triples_return = self._get_user_property_triples(return_type)
            return pd.DataFrame(triples_return)
    
    def get_item_property_triples(self, return_type='str'):
        if return_type == "int":
            triples_return = self._get_item_property_triples_int()
            return pd.DataFrame(triples_return)
        else:
            triples_return = self._get_item_property_triples(return_type)
            return pd.DataFrame(triples_return)

    def get_user_rated_items(self, user: UserNode) -> set[ItemNode]:
        return self.rating_edges[user]

    def add_node(self, node_for_adding: Node, **attr):
        super().add_node(node_for_adding, **attr)
        if isinstance(node_for_adding, ItemNode):
            self.item_nodes.add(node_for_adding)
        elif isinstance(node_for_adding, UserNode):
            self.user_nodes.add(node_for_adding)

    def add_edge(self, u_of_edge, v_of_edge, **attr):
        super().add_edge(u_of_edge, v_of_edge, **attr)
        data = self.get_edge_data(u_of_edge, v_of_edge, default={})
        edge_type = data.get("type")

        if edge_type == "rated":
            self.rating_edges[u_of_edge].add(v_of_edge)
            # Maintain the item->users mirror only when it already exists:
            # touching it here would materialise it on the very first rated
            # edge of every graph build, defeating the lazy build. When it is
            # absent, the edge is recorded in ``rating_edges`` and any later
            # build of the mirror will include it.
            inv = self._rating_item2users
            if inv is not None:
                inv[v_of_edge].add(u_of_edge)

    def remove_edge(self, u, v):
        if isinstance(u, UserNode) and isinstance(v, ItemNode):
            self.rating_edges[u].remove(v)
            # Keep the lazily-built item->users mirror in sync when it exists;
            # when it does not, the removal is already reflected in
            # ``rating_edges`` and any later build of the mirror will not
            # contain the edge, so there is nothing to update.
            inv = self._rating_item2users
            if inv is not None:
                users = inv.get(v)
                if users is not None:
                    users.discard(u)

        super().remove_edge(u, v)

    def remove_node(self, n):
        super().remove_node(n)
        if isinstance(n, ItemNode):
            self.item_nodes.remove(n)
            inv = self._rating_item2users
            if inv is not None:
                del inv[n]
            for user, items in self.rating_edges.items():
                if n in items:
                    self.rating_edges[user].remove(n)
        elif isinstance(n, UserNode):
            self.user_nodes.remove(n)
            del self.rating_edges[n]
            inv = self._rating_item2users
            if inv is not None:
                for item, users in inv.items():
                    if n in users:
                        users.discard(n)

    def remove_nodes(self, nodes):
        """Batch counterpart of :meth:`remove_node`.

        Removes several nodes at once. Where :meth:`remove_node` rescans the
        *opposite* adjacency dict once per removed node (O(N) per node), this
        prunes the bookkeeping structures in a single pass proportional only
        to the edges of the removed nodes (O(sum of their degrees)). The
        adjacency sets are mutated in place -- no copies are allocated -- so
        the peak memory does not grow; it shrinks as the removed members
        leave the sets.

        The result is identical to calling :meth:`remove_node` for each node
        in turn, and does not depend on the order of ``nodes``. (Unlike
        :meth:`remove_node`, nodes without any rating entry are tolerated
        instead of raising -- the single-node variant's ``del`` would fail
        on them.)
        """
        nodes = list(nodes)
        # Remove from the networkx structure first (raises for unknown nodes,
        # consistent with remove_node).
        for n in nodes:
            super().remove_node(n)

        user_removed = []
        item_removed = []
        for n in nodes:
            if isinstance(n, UserNode):
                self.user_nodes.remove(n)
                user_removed.append(n)
            elif isinstance(n, ItemNode):
                self.item_nodes.remove(n)
                item_removed.append(n)

        # Drop each removed node's own adjacency entry and prune the mirror
        # side in the same pass. The `in` guards make a mixed batch (users
        # and items removed together) safe: an edge whose counterpart was
        # also removed has already been dropped from the surviving dict, and
        # the guard also keeps the defaultdicts from re-creating entries.
        # The item->users mirror is only pruned when it already exists; when
        # it does not, the removals are reflected in ``rating_edges`` and any
        # later build of the mirror will not contain the removed entries.
        inv = self._rating_item2users
        for n in user_removed:
            items = self.rating_edges.pop(n, None)
            if items and inv is not None:
                for item in items:
                    if item in inv:
                        inv[item].discard(n)
        for n in item_removed:
            users = inv.pop(n, None) if inv is not None else None
            if users:
                for user in users:
                    if user in self.rating_edges:
                        self.rating_edges[user].discard(n)

    def convert_node_labels_to_integer(self, int_id_map: bool = False):
        if int_id_map:
            # Canonical, per-type, 0-based integer ids for the KGAT-family loaders.
            #
            # These loaders index their embedding tables by these ids and are
            # sensitive to the *layout* of the id space:
            #   users           -> [0, n_users)
            #   items          -> [0, n_items)            (offset by +n_users inside the
            #                                             KGAT/cFKG adjacency via col_pre/row_pre)
            #   property values -> [n_items, n_items + n_values)
            # so that n_entities = n_items + n_values.
            #
            # The graph structure is intentionally left keyed by the original node
            # objects (no networkx relabel): the int triples below only need the
            # *integers*, and consumers that rely on structural identity (e.g.
            # deep_walk_based) keep their original labels.
            users = sorted(self.user_nodes, key=lambda n: n.get_id())
            items = sorted(self.item_nodes, key=lambda n: n.get_id())
            n_users = len(users)
            n_items = len(items)

            user_id = {u: i for i, u in enumerate(users)}
            item_id = {it: i for i, it in enumerate(items)}

            # Property (value) nodes are the remaining nodes; compact them just
            # after the items so they occupy [n_items, n_items + n_values).
            value_id = {}
            for node in self.nodes():
                if node in user_id or node in item_id:
                    continue
                value_id[node] = n_items + len(value_id)

            # Deterministic, cached: idempotent for the lifetime of this graph.
            self._int_id_map = {
                "users": user_id,
                "items": item_id,
                "values": value_id,
                "n_users": n_users,
                "n_items": n_items,
                "n_values": len(value_id),
                "n_entities": n_items + len(value_id),
            }

            return self

        N = self.number_of_nodes()
        mapping = dict(zip(self.nodes(), range(N)))
        G = nx.relabel_nodes(self, mapping, copy=True)
        nx.set_node_attributes(G, {v: k for k, v in mapping.items()}, "old_label")

        G.item_nodes = self.item_nodes.copy()
        G.user_nodes = self.user_nodes.copy()
        G.rating_edges = self.rating_edges.copy()
        G.rating_item2users = self.rating_item2users.copy()

        return G

    def convert_back(self):
        mapping = {node: self.nodes[node]["old_label"] for node in self.nodes()}
        G = nx.relabel_nodes(self, mapping, copy=True)
        nx.set_node_attributes(G, {v: k for k, v in mapping.items()}, "old_label")

        G.item_nodes = self.item_nodes.copy()
        G.user_nodes = self.user_nodes.copy()
        G.rating_edges = self.rating_edges.copy()
        G.rating_item2users = self.rating_item2users.copy()

        return G
    
    def _get_ratings_triples(self, return_type):
        triples_return = {"head": [], "relation": [], "tail": []}
        
        ratings_dict = self.get_ratings_with_labels()
        desc = "Generating ratings triples"
        n_total = len(ratings_dict.keys())
        for user, ratings in tqdm(ratings_dict.items(), total=n_total, desc=desc):
            sorted_ratings = sorted(ratings, key=lambda x: x[1], reverse=True)
            for rating in sorted_ratings:
                # user
                if return_type == "str":
                    triples_return["head"].append(user.__str__())
                else:
                    triples_return["head"].append(user)
                # relation
                triples_return["relation"].append(f"rating{rating[1]}")
                # item
                if return_type == "str":
                    triples_return["tail"].append(rating[0].__str__())
                else:
                    triples_return["tail"].append(rating[0])

        return triples_return
    
    def _get_ratings_triples_int(self):
        triples_return = {"head": [], "relation": [], "tail": []}

        user_id = self._int_id_map["users"]
        item_id = self._int_id_map["items"]

        ratings = self.get_rating_edges()
        desc = "Generating ratings triples integer"
        for user, item in tqdm(ratings, desc=desc):
            # user -> canonical 0-based id in [0, n_users)
            triples_return["head"].append(user_id[user])
            # relation
            triples_return["relation"].append(1)
            # item -> canonical 0-based id in [0, n_items)
            triples_return["tail"].append(item_id[item])

        return triples_return
    
    def _get_user_property_triples(self, return_type):
        triples_return = {"head": [], "relation": [], "tail": []}

        user_properties = self.get_user_property_edges()
        desc = "Generating user properties triples"
        for user, user_property in tqdm(user_properties, desc=desc):
            # user
            if return_type == "str":
                triples_return["head"].append(user.__str__())
            else:
                triples_return["head"].append(user)
            # relation
            triples_return["relation"].append(user_property.get_property_type())
            # item
            triples_return["tail"].append(user_property.get_id())

        return triples_return
    
    def _get_user_property_triples_int(self, relation_id_start: int = 2):
        triples_return = {"head": [], "relation": [], "tail": []}

        property_types = {'rating': relation_id_start}
        mirror_G = self.convert_back()
        int_edges_list = list(self.edges())
        desc = "Generating item properties triples int"
        for idx, pair in tqdm(enumerate(mirror_G.edges()), desc=desc):
            if isinstance(pair[0], UserNode) and isinstance(pair[1], PropertyNode):
                if pair[1].get_property_type() not in property_types:
                    property_types[pair[1].get_property_type()] = max(property_types.values()) + 1
                # user
                triples_return["head"].append(int(int_edges_list[idx][0]))
                # relation
                triples_return["relation"].append(property_types[pair[1].get_property_type()])
                # item
                triples_return["tail"].append(int(int_edges_list[idx][1]))

            elif isinstance(pair[0], PropertyNode) and isinstance(pair[1], UserNode):
                if pair[0].get_property_type() not in property_types:
                    property_types[pair[0].get_property_type()] = max(property_types.values()) + 1
                # user
                triples_return["head"].append(int(int_edges_list[idx][1]))
                # relation
                triples_return["relation"].append(property_types[pair[0].get_property_type()])
                # item
                triples_return["tail"].append(int(int_edges_list[idx][0]))

        return triples_return
    
    def _get_item_property_triples(self, return_type):
        triples_return = {"head": [], "relation": [], "tail": []}

        item_properties = self.get_item_property_edges()
        desc = "Generating item properties triples"
        for item, item_property in tqdm(item_properties, desc=desc):
            # user
            if return_type == "str":
                triples_return["head"].append(item.__str__())
            else:
                triples_return["head"].append(item)
            # relation
            triples_return["relation"].append(item_property.get_property_type())
            # item
            triples_return["tail"].append(item_property.get_id())

        return triples_return
    
    def _get_item_property_triples_int(self, relation_id_start: int = 1):
        triples_return = {"head": [], "relation": [], "tail": []}

        property_types = {'rating': relation_id_start}
        item_id = self._int_id_map["items"]
        value_id = self._int_id_map["values"]

        item_properties = self.get_item_property_edges()
        desc = "Generating item properties triples int"
        for item, value in tqdm(item_properties, desc=desc):
            if value.get_property_type() not in property_types:
                property_types[value.get_property_type()] = max(property_types.values()) + 1
             # head -> item, 0-based id in [0, n_items)
            triples_return["head"].append(item_id[item])
             # relation
            triples_return["relation"].append(property_types[value.get_property_type()])
             # tail -> property value, 0-based id in [n_items, n_items + n_values)
            triples_return["tail"].append(value_id[value])

        return triples_return


    def __read_csv(self, path: str, needed: list | None = None) -> pd.DataFrame:
        """Read a dataset CSV, optionally loading only the needed columns.

        ``needed`` lists *logical* column names (the part before the
        ``::type`` suffix in the file header). When given, only those columns
        are parsed -- large files that carry columns the configuration never
        uses (e.g. the citation datasets' context columns in ``rating.csv``)
        are no longer read into memory. When ``None`` the whole file is read,
        as before.
        """
        if needed is not None:
            header = pd.read_csv(path, nrows=0)
            # Map logical name -> the file's actual column name (with its
            # ``::type`` suffix, if any).
            by_logical = {}
            for col in header.columns:
                by_logical.setdefault(col.split(self.datatype_separator)[0], col)
            missing = [name for name in needed if name not in by_logical]
            if missing:
                raise KeyError(
                    f"column(s) {missing} requested from {path} but not found "
                    f"in its header {list(header.columns)}")
            df = pd.read_csv(path, usecols=[by_logical[name] for name in needed])
        else:
            df = pd.read_csv(path)
        col_names = []
        for col in df.columns:
            try:
                col_name, data_type = col.split("::")
                col_names.append(col_name)

                if data_type == "string":
                    df[col] = df[col].astype(str)
                elif data_type == "string_list":
                    df[col] = df[col].apply(lambda x: str(x).split("::"))
                elif data_type == "number":
                    df[col] = pd.to_numeric(df[col])
            except Exception:  # noqa: BLE001
                print(
                    f"Couldn't parse data type of column named {col}. Should be col_name::data_type"
                )
                print("Supported types are: string, string_list, number")
                sys.exit()
        df.columns = col_names

        return df

    def _add_item_info(self, item, enrich):
        # Extracting info from .csv -- read only the columns the
        # configuration actually uses (item_id + the declared extra features)
        # so files carrying unused columns are not loaded into memory.
        extra_features = get_optional_argument(item, "extra_features", [])
        df_item = self.__read_csv(item["path"], needed=["item_id"] + list(extra_features))
        df_item = df_item[["item_id"] + extra_features]
        if enrich is not None:
            # Merging info from original dataset and enriched. The map file's
            # columns all become properties of the merge result, so it is read
            # in full; the enriched file is narrowed to item_id + the
            # properties the enrich config declares.
            df_map = self.__read_csv(enrich["map_path"])
            df_item = pd.merge(df_item, df_map, on="item_id", how="left")
            if enrich["remove_unmatched"]:
                df_item = df_item[df_item["URI"].notna()]

            df_enriched = self._get_enrich_dataframe(**enrich)
            df_item = pd.merge(df_item, df_enriched, on="item_id", how="left")

        # Creating graph from dataframe
        desc = "Adding item info into network"
        n_items = df_item.shape[0]
        properties = list(df_item.columns)
        properties.remove("item_id")

        # Adding item nodes and properties nodes
        for _, row in tqdm(df_item.iterrows(), total=n_items, desc=desc):
            item_node = ItemNode(row["item_id"])
            self.add_node(item_node)

            for property_ in properties:
                self._add_node_property(item_node, row, property_)

    def _add_node_property(self, source: Node, row: pd.Series, property_: str):
        prop_value = row[property_]
        if not isinstance(prop_value, list) and pd.notna(prop_value):
            # Single property_
            property_node = PropertyNode(row[property_], property_)
            self.add_edge(source, property_node, type="has_property")
        elif isinstance(prop_value, list):
            # Multiples properties
            for value in row[property_]:
                property_node = PropertyNode(value, property_)
                self.add_edge(source, property_node, type="has_property")

    def _get_optional_argument(self, config, key, default):
        try:
            return config[key]
        except KeyError:
            return default

    def _get_enrich_dataframe(self, **enrich_config):
        properties = enrich_config["properties"]
        df_enriched = self.__read_csv(enrich_config["enrich_path"],
                                      needed=["item_id"] + list(properties))
        df_enriched = df_enriched[["item_id"] + properties]

        return df_enriched

    def _add_user_info(self, user):
        extra_features = get_optional_argument(user, "extra_features", [])
        df_user = self.__read_csv(user["path"],
                                  needed=["user_id"] + list(extra_features))
        df_user = df_user[["user_id"] + extra_features]

        total_users = df_user.shape[0]
        desc = "Adding user info into network"
        properties = list(df_user.columns)
        properties.remove("user_id")

        for _, row in tqdm(df_user.iterrows(), total=total_users, desc=desc):
            user_node = UserNode(row["user_id"])
            self.add_node(user_node)

            for property_ in properties:
                self._add_node_property(user_node, row, property_)

    def _add_ratings(self, ratings):
        extra_features = get_optional_argument(ratings, "extra_features", [])
        needed = ["user_id", "item_id", "rating"]
        if ratings["timestamp"]:
            needed.append("timestamp")
        needed += list(extra_features)
        df_ratings = self.__read_csv(ratings["path"], needed=needed)
        total_ratings = df_ratings.shape[0]
        desc = "Adding ratings into network"

        for _, row in tqdm(df_ratings.iterrows(), total=total_ratings, desc=desc):
            item_node = ItemNode(row["item_id"])
            user_node = UserNode(row["user_id"])

            if item_node in self and user_node in self:
                attrs = {"type": "rated", "rating": row["rating"]}
                if ratings["timestamp"]:
                    attrs["timestamp"] = row["timestamp"]

                self.add_edge(user_node, item_node, **attrs)

                for property_ in extra_features:
                    self._add_node_property(item_node, row, property_)

    def _add_social_links(self, social):
        df_social = self.__read_csv(social["path"], needed=["user1", "user2"])
        total_links = df_social.shape[0]
        desc = "Adding social links between users into network"

        for _, row in tqdm(df_social.iterrows(), total=total_links, desc=desc):
            user1_node = UserNode(row["user1"])
            user2_node = UserNode(row["user2"])

            if user1_node in self and user2_node in self:
                self.add_edge(user1_node, user2_node)
