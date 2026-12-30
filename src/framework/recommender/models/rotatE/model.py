import typing as t

import numpy as np
import torch
from pykeen.datasets import Dataset
from pykeen.pipeline import pipeline
from pykeen.triples import TriplesFactory
from sklearn.neighbors import NearestNeighbors

from framework.dataloader.graph.node import ItemNode, UserNode
from framework.recommender.utils.device import resolve_device
from framework.recommender.utils.pykeen_eval import resolve_evaluator
from framework.recommender.utils.triples import as_string_triples

from ...recommender import Recommender

"""
    Recommender base class
"""


class RotatE(Recommender):
    def __init__(
        self,
        config: dict,
        embedding_dim: int = 200,
        entity_initializer=None,
        relation_initializer=None,
        relation_constrainer=None,
        regularizer=None,
        regularizer_kwargs=None,
        epochs: int = 5,
        seed: int = 42,
        evaluation_fallback: bool = True,
        all_recs: bool = False,
        triples: str = "all",
        device: str = "auto",
    ):
        super().__init__(config)
        self.embedding_dim = embedding_dim
        self.entity_initializer = entity_initializer
        self.relation_initializer = relation_initializer
        self.relation_constrainer = relation_constrainer
        self.regularizer = regularizer
        self.regularizer_kwargs = regularizer_kwargs
        self.epochs = epochs
        self.seed = seed
        self.evaluation_fallback = evaluation_fallback
        self.all_recs = all_recs
        self.triples = triples
        self.device = device
        self._triples = None
        self._embedding = {}

    def name(self):
        text = "RotatE based model + cosine similarity"
        text += f";embedding_dim={self.embedding_dim};entity_initializer={self.entity_initializer};relation_initializer={self.relation_initializer};relation_constrainer={self.relation_constrainer};regularizer={self.regularizer};epochs={self.epochs};seed={self.seed};triples={self.triples}"
        return text

    def train(self, G_train, ratings_train):
        self.G_train = G_train
        if self.triples == "all":
            self._triples = G_train.get_all_triples()
        elif self.triples == "ratings":
            self._triples = G_train.get_ratings_triples()
        self.fit()

    def get_recommendations(self, k: int = 5) -> t.Dict[UserNode, t.List[ItemNode]]:
        """
        :param k: cutoff recommendation (int)
        :return dict of recommendations for each user
            of type {user1: [item1, item2]}
        """
        users = list(self.G_train.get_user_nodes())
        items = list(self.G_train.get_item_nodes())

        users_embeddings = np.array([self._embedding[user] for user in users])
        items_embeddings = np.array([self._embedding[item] for item in items])

        n_neighbors = self._get_n_neighbors(users, items, k)
        knn = NearestNeighbors(n_neighbors=n_neighbors, metric="cosine")
        knn.fit(items_embeddings)
        rec_indices = knn.kneighbors(users_embeddings, return_distance=False)

        recommendations = {}
        for user_idx, user in enumerate(users):
            rated_items = self.G_train.get_user_rated_items(user)
            recs = []
            for item_idx in rec_indices[user_idx]:
                item = items[item_idx]
                if item not in rated_items:
                    recs.append(item)
                    if not self.all_recs and len(recs) == k:
                        break

            recommendations[user] = recs

        return recommendations

    def get_user_recommendation(self, user: UserNode, k: int = 5):
        raise NotImplementedError(
            "Override get_user_recommendation() for your model subclass."
        )

    def fit(self):
        triples = TriplesFactory.from_labeled_triples(
            as_string_triples(self._triples[["head", "relation", "tail"]]).values,
            create_inverse_triples=False,
            entity_to_id=None,
            relation_to_id=None,
            compact_id=False,
            filter_out_candidate_inverse_relations=True,
            metadata=None,
        )

        dataset = Dataset.from_tf(triples, ratios=[0.95, 0.05, 0.0])
        entity_to_id = dataset.entity_to_id

        device = resolve_device(self.device)
        evaluator, evaluator_kwargs = resolve_evaluator(
            device, triples.num_entities, self.embedding_dim
        )

        result = pipeline(
            dataset=dataset,
            model="RotatE",
            model_kwargs=dict(
                embedding_dim=self.embedding_dim,
                entity_initializer=self.entity_initializer,
                relation_initializer=self.relation_initializer,
                relation_constrainer=self.relation_constrainer,
                regularizer=self.regularizer,
                regularizer_kwargs=self.regularizer_kwargs,
            ),
            epochs = self.epochs,
            random_seed = self.seed,
            evaluation_fallback = self.evaluation_fallback,
            device=device,
            evaluator=evaluator,
            evaluator_kwargs=evaluator_kwargs,
        )
        model = result.model

        users_iter = self.G_train.get_user_nodes()
        items_iter = self.G_train.get_item_nodes()

        users = list(users_iter)
        items = list(items_iter)

        # deal with entities that might have not been embedded
        users_indices, users_no_embedding = [], []
        for user in users_iter:
            try:
                users_indices.append(entity_to_id[user.__str__()])
            except:
                users_no_embedding.append(user)
                users.remove(user)
                continue
        users_indices = torch.LongTensor(users_indices)

        items_indices, items_no_embedding = [], []
        for item in items_iter:
            try:
                items_indices.append(entity_to_id[item.__str__()])
            except:
                items_no_embedding.append(item)
                items.remove(item)
                continue
        items_indices = torch.LongTensor(items_indices)

        users_embeddings = (model.entity_representations[0](indices=users_indices).detach().cpu().numpy())
        items_embeddings = (model.entity_representations[0](indices=items_indices).detach().cpu().numpy())

        concat_users_embeddings, concat_items_embeddings = np.zeros((len(users_embeddings), self.embedding_dim*2)), np.zeros((len(items_embeddings), self.embedding_dim*2))

        # complex data not supported by sklearn
        for index, ue in enumerate(users_embeddings):
            concat_users_embeddings[index] = np.concatenate((np.real(ue), np.imag(ue)))
        for index, ie in enumerate(items_embeddings):
            concat_items_embeddings[index] = np.concatenate((np.real(ie), np.imag(ie)))

        if len(users_no_embedding) > 0:
            concat_users_embeddings = np.concatenate((concat_users_embeddings, np.zeros((len(users_no_embedding), self.embedding_dim*2), dtype=concat_users_embeddings.dtype)), axis=0)
            users = users + users_no_embedding

        if len(items_no_embedding) > 0:
            concat_items_embeddings = np.concatenate((concat_items_embeddings, np.zeros((len(items_no_embedding), self.embedding_dim*2), dtype=concat_items_embeddings.dtype)), axis=0)
            items = items + items_no_embedding

        for index, user in enumerate(users):
            self._embedding[user] = concat_users_embeddings[index]

        for index, item in enumerate(items):
            self._embedding[item] = concat_items_embeddings[index]

    def _get_n_neighbors(self, users, items, top_k):
        n_neighbors = 0
        if self.all_recs:
            n_neighbors = len(items)
        else:
            max_recs = 0
            for user in users:
                rated_items = self.G_train.get_user_rated_items(user)
                if len(rated_items) > max_recs:
                    max_recs = len(rated_items)
            n_neighbors = min(max_recs + top_k, len(items))

        return n_neighbors
