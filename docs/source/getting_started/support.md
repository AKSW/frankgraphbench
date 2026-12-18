# Supported Datasets, Models and Others

## Datasets

Currently the supported datasets are:

| Dataset | #items matched | #items | name |
|---------|---------------|---|-----|
|[MovieLens-100k](https://grouplens.org/datasets/movielens/100k/)|1411|1681|ml-100k|
|[MovieLens-1M](https://grouplens.org/datasets/movielens/1m/)|3253|3883|ml-1m|
|[LastFM-hetrec-2011](https://grouplens.org/datasets/hetrec-2011/)|8628|17632|lastfm|
|[Douban-Movie-Short-Comments-Dataset](https://www.kaggle.com/datasets/utmhikari/doubanmovieshortcomments/data)|24|28|douban-movie|
|[MIND-small](https://msnews.github.io/)|30409|51282|mind-small|
|[Yelp-Dataset](https://www.yelp.com/dataset/download)|---|150348|yelp|
|[Amazon-Video-Games-5](https://nijianmo.github.io/amazon/index.html)|---|21106|amazon-video_games-5|

Dataset enrichment is done through a fixed DBpedia endpoint available at a [Virtuoso endpoint](https://dbfk25.aksw.org/sparql), with raw files download [available](https://dbfk25.aksw.org).

## Models

Currently the supported Recommender System models are:

### deepwalk_based
- Node embedding based model (Node2Vec) + cosine similarity. (DeepWalk equivalent model can be run by setting the parameters `p` and `q` to `1.0`)
  - References:
    - DeepWalk: Bryan Perozzi, Rami Al-Rfou, and Steven Skiena. 2014. Deepwalk: Online learning of social representations. In Proceedings of the 20th ACM SIGKDD international conference on Knowledge discovery and data mining. 701–710.
    - node2vec: Aditya Grover and Jure Leskovec. 2016. node2vec: Scalable feature learning for networks. In Proceedings of the 22nd ACM SIGKDD international conference on Knowledge discovery and data mining. 855–864.
  - Main parameters
    - `walk_len`: random walk length that determines how many nodes will be explored in a single walk.
    - `n_walks`: number of random walks for each node.
    - `p`: likelihood of returning to the previous node, promoting more exploration of local structures.
    - `q`: likelihood of moving away from the previous node, promoting more exploration of different parts of the graph.
    - `embedding_size`: embedding size, usually between 64 and 128.
    - `window_size`: word2vec window size, where it determines how many of the "words" within the walk length will impact the skipgram model calculation. Usually is a smaller value than the walk length.
    - `seed`: seed (default `42`) for the random walks and the Word2Vec initialization, so the sampled walks and resulting embeddings are reproducible run-to-run.
    - `walk_workers`: (optional) number of worker processes for the random-walk phase. When omitted, the walker uses half of the available CPU cores if its shared-memory fast path is available, or a quarter otherwise (emitting a warning). The graph is shared with the workers through a shared-memory block and is never duplicated, so the memory footprint does not grow with the worker count, and the walks are identical for any worker count. Distinct from `workers`, which feeds the Word2Vec training.

### transE
- TransE graph embedding + cosine similarity.
  - Reference: Antoine Bordes, Nicolas Usunier, Alberto Garcia-Duran, Jason Weston, and Oksana Yakhnenko. 2013. Translating embeddings for modeling multi-relational data. Advances in neural information processing systems 26 (2013).
  - Main parameters
    - `embedding_dim`: the entity embedding dimension, usually between `50` and `300`.
    - `scoring_fct_norm`: the norm applied in the interaction function, usually `1` or `2`.
    - `epochs`: number of training iterations.
    - `seed`: seed for the sampling of the triples during training, testing and validation.
    - `triples`: if the model is going to be trained using all triples or just rating typed triples, either `"all"` or `"ratings"`.

### transH
- TransH graph embedding + cosine similarity.
  - Reference: Zhen Wang, Jianwen Zhang, Jianlin Feng, and Zheng Chen. 2014. Knowledge graph embedding by translating on hyperplanes. In Proceedings of the AAAI conference on artificial intelligence, Vol. 28.
  - Main parameters
    - `embedding_dim`: the entity embedding dimension, usually between `50` and `300`.
    - `scoring_fct_norm`: the norm applied in the interaction function, usually `1` or `2`.
    - `epochs`: number of training iterations.
    - `seed`: seed for the sampling of the triples during training, testing and validation.
    - `triples`: if the model is going to be trained using all triples or just rating typed triples, either `"all"` or `"ratings"`.

### transR
- TransR graph embedding + cosine similarity.
  - Reference: Yankai Lin, Zhiyuan Liu, Maosong Sun, Yang Liu, and Xuan Zhu. 2015. Learning entity and relation embeddings for knowledge graph completion. In Proceedings of the AAAI conference on artificial intelligence, Vol. 29.
  - Main parameters
    - `embedding_dim`: the entity embedding dimension, usually between `50` and `300`.
    - `relation_dim`: the relation embedding dimension, usually equal or smaller than `embedding_dim`.
    - `scoring_fct_norm`: the norm applied in the interaction function, usually `1` or `2`.
    - `epochs`: number of training iterations.
    - `seed`: seed for the sampling of the triples during training, testing and validation.
    - `triples`: if the model is going to be trained using all triples or just rating typed triples, either `"all"` or `"ratings"`.

### transD
- TransD graph embedding + cosine similarity.
  - Reference: Guoliang Ji, Shizhu He, Liheng Xu, Kang Liu, and Jun Zhao. 2015. Knowledge graph embedding via dynamic mapping matrix. In Proceedings of the 53rd annual meeting of the association for computational linguistics and the 7th international joint conference on natural language processing (volume 1: Long papers). 687–696.
  - Main parameters
    - `embedding_dim`: the entity embedding dimension, usually between `50` and `300`.
    - `relation_dim`: the relation embedding dimension, usually equal or smaller than `embedding_dim`.
    - `epochs`: number of training iterations.
    - `seed`: seed for the sampling of the triples during training, testing and validation.
    - `triples`: if the model is going to be trained using all triples or just rating typed triples, either `"all"` or `"ratings"`.

### tuckER
- TuckER graph embedding + cosine similarity.
  - Reference: Ivana Balažević, Carl Allen, and Timothy M Hospedales. 2019. Tucker: Tensor factorization for knowledge graph completion. arXiv preprint arXiv:1901.09590 (2019).
  - Main parameters
    - `embedding_dim`: the entity embedding dimension.
    - `relation_dim`: the relation embedding dimension, usually equal or smaller than `embedding_dim`.
    - `dropout_0`: the first dropout, `cf.formula`.
    - `dropout_1`: the second dropout, `cf.formula`.
    - `dropout_2`: the third dropout, `cf.formula`.
    - `apply_batch_normalization`: whether to apply batch normalization (`bool`).
    - `epochs`: number of training iterations.
    - `seed`: seed for the sampling of the triples during training, testing and validation.
    - `triples`: if the model is going to be trained using all triples or just rating typed triples, either `"all"` or `"ratings"`.

### rESCAL
- RESCAL graph embedding + cosine similarity.
  - Reference: Maximilian Nickel, Volker Tresp, Hans-Peter Kriegel, et al. 2011. A three-way model for collective learning on multi-relational data. In Icml, Vol. 11. 3104482–3104584.
  - Main parameters
    - `embedding_dim`: the entity embedding dimension, usually between `50` and `300`.
    - `epochs`: number of training iterations.
    - `seed`: seed for the sampling of the triples during training, testing and validation.
    - `triples`: if the model is going to be trained using all triples or just rating typed triples, either `"all"` or `"ratings"`.

### distMult
- DistMult graph embedding + cosine similarity.
  - Reference: Bishan Yang, Scott Wen-tau Yih, Xiaodong He, Jianfeng Gao, and Li Deng. 2015. Embedding Entities and Relations for Learning and Inference in Knowledge Bases. In Int. Conference on Learning Representations. ICLR, San Diego, CA, USA, 1–12.
  - Main parameters
    - `embedding_dim`: the entity embedding dimension.
    - `epochs`: number of training iterations.
    - `seed`: seed for the sampling of the triples during training, testing and validation.
    - `triples`: if the model is going to be trained using all triples or just rating typed triples, either `"all"` or `"ratings"`.

### complEx
- ComplEx graph embedding + cosine similarity.
  - Reference: Théo Trouillon, Johannes Welbl, Sebastian Riedel, Éric Gaussier, and Guillaume Bouchard. 2016. Complex embeddings for simple link prediction. In International conference on machine learning. PMLR, 2071–2080.
  - Main parameters
    - `embedding_dim`: the entity embedding dimension.
    - `epochs`: number of training iterations.
    - `seed`: seed for the sampling of the triples during training, testing and validation.
    - `triples`: if the model is going to be trained using all triples or just rating typed triples, either `"all"` or `"ratings"`.

### rotatE
- RotatE graph embedding + cosine similarity.
  - Reference: Zhiqing Sun, Zhi-Hong Deng, Jian-Yun Nie, and Jian Tang. 2019. RotatE: Knowledge Graph Embedding by Relational Rotation in Complex Space. In Int. Conference on Learning Representations. Openreview, Louisiana, United States, 1–18.
  - Main parameters
    - `embedding_dim`: the entity embedding dimension.
    - `epochs`: number of training iterations.
    - `seed`: seed for the sampling of the triples during training, testing and validation.
    - `triples`: if the model is going to be trained using all triples or just rating typed triples, either `"all"` or `"ratings"`.

### ePHEN
- EPHEN embedding propagation + start embedding model + cosine similarity.
  - Reference: Paulo do Carmo and Ricardo Marcacini. 2021. Embedding propagation over heterogeneous event networks for link prediction. In 2021 IEEE International Conference on Big Data (Big Data). 4812–4821.
  - Main parameters
    - `embedding_model`: the start embedding model name, either a Hugging Face sentence transformer model or a previously implemented graph embedding model.
    - `embedding_model_kwargs`: arguments for the starting embedding model.
    - `embed_with`: either the `column_name` for the item property that contains text data, or `"graph"` when using a previously implemented graph embedding model.
    - `iterations`: the number of iterations for the regularization propagation.
    - `mi`: the mi factor number that dictates how much of the start embedding will affect the final embedding, values fluctuate between `0` and `1`.

### entity2rec
- Entity2Rec recommendation model based on Node2Vec.
  - Reference: Palumbo, Enrico, Giuseppe Rizzo, and Raphaël Troncy. 2017. Entity2rec: Learning user-item relatedness from knowledge graphs for top-n item recommendation. Proceedings of the eleventh ACM conference on recommender systems. 32-36.
  - Main parameters
    - `embedding_model`: the embedding model name of a previously implemented graph embedding model.
    - `embedding_model_kwargs`: arguments for the embedding model.
    - `collab_only`: using only collaboration filtering properties' embeddings for the recommendations.
    - `content_only`: using only item content properties' embeddings for the recommendations.
    - `social_only`: using only user social interaction properties' embeddings for the recommendations.
    - `workers`: the number of threads to be used in creating candidates for recommendations. `-1` automatically inputs the number of cores as the amount of workers. number of physical cores is recommended in case the computer needs to be usable for other tasks.
    - `frac_negative_candidates`: calculates a fraction from the amount of unrated items for a user to be used in the train data. Values between `0` and `1` with `0.1` recommended.
    - `seed`: seed for fixing the sampling of negative and positive examples for training.
    - `relevance`: the necessary relevance of an evaluation from a user to be counted as a recommendation.

### bPRMF
- BPR: Bayesian Personalized Ranking from Implicit Feedback.
  - Reference for implementation: Xiang Wang, Xiangnan He, Yixin Cao, Meng Liu and Tat-Seng Chua. 2019. KGAT: Knowledge Graph Attention Network for Recommendation. KDD '19: Proceedings of the 25th ACM SIGKDD International Conference on Knowledge Discovery & Data Mining. 950-958. Proposed in: Steffen Rendle, Christoph Freudenthaler, Zeno Gantner, and Lars Schmidt-Thieme. 2009. BPR: Bayesian personalized ranking from implicit feedback. Proceedings of the Twenty-Fifth Conference on Uncertainty in Artificial Intelligence (UAI '09). 452–461.
  - Main parameters
    - `embed_size`: the embedding vector size.
    - `epoch`: the amount of epochs to be used during the training of the graph neural network.
    - `validate_factor`: the amount of epochs where a validation for possible early stopping is triggered.
    - `validate_frac`: the fraction amount of the training triples to be used for validation.
    - `random_seed`: the seed for separating the validation set.
    - `test_flag`: the type of testing to be executed during validation.
    - `ks`: the evaluation type for validation.

### cKE
- CKE: Collaborative Knowledge Base Embedding for Recommender Systems.
  - Reference for implementation: Xiang Wang, Xiangnan He, Yixin Cao, Meng Liu and Tat-Seng Chua. 2019. KGAT: Knowledge Graph Attention Network for Recommendation. KDD '19: Proceedings of the 25th ACM SIGKDD International Conference on Knowledge Discovery & Data Mining. 950-958. Proposed in: Fuzheng Zhang, Nicholas Jing Yuan, Defu Lian, Xing Xie, and Wei-Ying Ma. 2016. Collaborative Knowledge Base Embedding for Recommender Systems. KDD '16: Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining. 353–362.
  - Main parameters
    - `embed_size`: the embedding vector size.
    - `kge_size`: vector size of the knowledge graph embedding.
    - `epoch`: the amount of epochs to be used during the training of the graph neural network.
    - `validate_factor`: the amount of epochs where a validation for possible early stopping is triggered.
    - `validate_frac`: the fraction amount of the training triples to be used for validation.
    - `random_seed`: the seed for separating the validation set.
    - `test_flag`: the type of testing to be executed during validation.
    - `ks`: the evaluation type for validation.


### cFKG
- CFKG: Collaborative Filtering Knowledge Graph for Recommendation.
  - Reference for implementation: Xiang Wang, Xiangnan He, Yixin Cao, Meng Liu and Tat-Seng Chua. 2019. KGAT: Knowledge Graph Attention Network for Recommendation. KDD '19: Proceedings of the 25th ACM SIGKDD International Conference on Knowledge Discovery & Data Mining. 950-958. Proposed in: Qingyao Ai, Vahid Azizi, Xu Chen, and Yongfeng Zhang. 2018. Learning Heterogeneous Knowledge Base Embeddings for Explainable Recommendation. arXiv:1805.03352.
  - Main parameters
    - `embed_size`: the embedding vector size.
    - `kge_size`: vector size of the knowledge graph embedding.
    - `epoch`: the amount of epochs to be used during the training of the graph neural network.
    - `validate_factor`: the amount of epochs where a validation for possible early stopping is triggered.
    - `validate_frac`: the fraction amount of the training triples to be used for validation.
    - `random_seed`: the seed for separating the validation set.
    - `test_flag`: the type of testing to be executed during validation.
    - `ks`: the evaluation type for validation.

### kGAT
- KGAT: Knowledge Graph Attention Network for Recommendation.
  - Reference: Xiang Wang, Xiangnan He, Yixin Cao, Meng Liu and Tat-Seng Chua. 2019. KGAT: Knowledge Graph Attention Network for Recommendation. KDD '19: Proceedings of the 25th ACM SIGKDD International Conference on Knowledge Discovery & Data Mining. 950-958.
  - Main parameters
    - `embed_size`: the embedding vector size.
    - `kge_size`: vector size of the knowledge graph embedding.
    - `layer_size`: list with the embedding size of each GNN layer.
    - `batch_size_kg`: batch size used for the knowledge graph (phase II) part.
    - `node_dropout`: per-layer node dropout rate.
    - `mess_dropout`: per-layer message dropout rate.
    - `use_att`: when `True`, the attentive laplacian matrix A is re-estimated every epoch.
    - `use_kge`: when `True`, the knowledge graph embedding (TransE) part is trained.
    - `adj_type`: type of adjacency (`si`, `bi`, ...); `adj_uni_type`: how adjacency variants are combined (`sum`, ...).
    - `alg_type`: GNN aggregation variant (`bi`, `gcn`, `graphsage`, ...).
    - `device`: execution device, `auto` (CUDA -> Metal/MPS -> CPU), `cpu`, `cuda`, or `mps`.
    - `epoch`: the amount of epochs to be used during the training of the graph neural network.
    - `validate_factor`: the amount of epochs where a validation for possible early stopping is triggered.
    - `validate_frac`: the fraction amount of the training triples to be used for validation.
    - `random_seed`: the seed for separating the validation set.
    - `test_flag`: the type of testing to be executed during validation.
    - `ks`: the evaluation type for validation.
  - Attentive matrix A (Oct 2026):
    - KGAT re-estimates the attentive adjacency A at every epoch from the current
      embeddings (`update_attentive_A`) and feeds the updated A back into the GNN
      for the next forward pass. This is the intended KGAT behaviour and is what
      allows the attention over the knowledge-graph edges to evolve as training
      progresses.
    - The original TensorFlow port captured the GNN's sparse adjacency *once* at
      graph-construction time, so the per-epoch re-estimation of A was computed but
      never re-plugged into the already-built GNN computation graph; the GNN
      effectively kept operating on the *initial* adjacency. That mismatch is a
      likely explanation for the lower-than-expected KGAT scores observed in the
      previous version.
    - The PyTorch implementation fixes this: `update_attentive_A` rebuilds the
      sparse tensor consumed by the GNN (`_A_sparse`) at the end of every call, so
      each epoch's message passing runs on the freshly re-estimated attentive
      adjacency. This applies to `use_att=True` and to the `gcn`/`graphsage`
      aggregation variants, which read the same adjacency.

### coLaKG
- CoLaKG: Comprehending knowledge graphs with large language models for recommender systems
  - Reference: Cui, Z., Weng, Y., Tang, X., Lyu, F., Liu, D., He, X., & Ma, C. (2025, July). Comprehending knowledge graphs with large language models for recommender systems. In Proceedings of the 48th international ACM SIGIR conference on research and development in information retrieval (pp. 1229-1239).
  - Large-language-model augmented knowledge-graph recommender. Items and users are
    described by an LLM (an Ollama chat model) using the knowledge graph, the
    descriptions are embedded by an LLM embedding model, and these *semantic*
    embeddings are combined with a LightGCN-style graph neural network (with an
    attentive neighborhood aggregation) trained with BPR loss.
  - Main parameters
    - `item_name`: the property type used to name items in the item prompts (e.g. `movie_title`).
    - `model_host`: base URL of the Ollama server (e.g. `http://localhost:11434`).
    - `model_name`: chat LLM model name used to generate the item/user semantic descriptions.
    - `emb_model_name`: LLM embedding model name used to embed the generated descriptions.
    - `item_system_prompt`: system prompt sent to the LLM for item descriptions (mandatory, no default).
    - `user_system_prompt`: system prompt sent to the LLM for user descriptions (mandatory, no default).
    - `walk_len`: length of the random walk used to build the user-centered prompt context.
    - `walk_seed`: seed (default `42`) for the user random walks, so the user prompts (and their cache) are reproducible run-to-run.
    - `walk_workers`: (optional) number of worker processes for the user random-walk phase. When omitted, the walker uses half of the available CPU cores if its shared-memory fast path is available, or a quarter otherwise (emitting a warning). The graph is shared with the workers through a shared-memory block and is never duplicated, so the memory footprint does not grow with the worker count, and the walks are identical for any worker count.
    - `latent_dim_rec`: size of the learned LightGCN embedding (`latent_dim`).
    - `lightGCN_n_layers`: number of LightGCN propagation layers.
    - `semantic_hid_dim`: hidden dimension of the attention over semantic neighbors.
    - `neighbor_k`: number of semantic nearest neighbors used to build the neighbor adjacency.
    - `use_drop_edge`: when truthy, drops edges during training.
    - `keep_prob`: edge keep probability used by the dropout.
    - `dropout_i`, `dropout_u`, `dropout_n`: item, user, and neighbor dropout rates.
    - `bpr_batch_size`: batch size for BPR training.
    - `test_u_batch_size`: number of users per batch during evaluation.
    - `lr`: learning rate; `decay`: weight decay.
    - `epochs`: number of training epochs.
    - `validate_frac`: fraction of the training triples used for the internal validation.
    - `validate_seed`: seed for splitting the validation set.
    - `item_llm_limit` / `user_llm_limit`: optional cap on the number of LLM/embedding calls per target (`null` uses every node); useful for smoke-testing.
    - `think`: explicit Ollama thinking control for the chat requests (`false` (default) disables reasoning, `true` forces it on, `null` omits the parameter and lets the server apply the model default). Ollama accepts `think` for every model and handles models without thinking support accordingly, so the default is safe everywhere.
    - `unload_every_n`: (optional) unload the chat/embedding model after every N Ollama requests (`keep_alive: 0`). Models served by Ollama's MLX runner keep a prefix cache that grows per distinct prompt until the model is unloaded (ollama/ollama#16698, #17924, #19886, #19891), so a periodic unload bounds the memory growth of long generation runs at the cost of a model reload per cycle. `null` (default) disables it.
    - `cache_write_every`: (optional) persist the LLM-response and embedding caches every N generated entries instead of only once at the end, so an interrupted run resumes from the partial cache instead of losing all its work. `null` (default) disables the incremental writes.
    - `memory_watch_interval` / `memory_limit_gb`: (optional) watchdog that samples the loaded model's size (via `/api/ps`) and the system memory every N requests (default `25`) and logs them; when `memory_limit_gb` is set and the model's loaded size exceeds it, the model is unloaded as an emergency reset of the MLX prefix cache. Watchdog failures are logged and never abort the run.
    - `device`: execution device (`auto` (CUDA -> CPU), `cpu`, or `cuda`).
  - LLM response cache:
    - coLaKG sends item and user prompts to an LLM to produce semantic
      descriptions, then embeds them. To avoid re-running this expensive step, the
        LLM *responses* are cached on disk under a dedicated top-level `caches/`
        folder -- a sibling of `datasets/` and `src/`, one level *behind* `src/` --
        because the cache is generated data rather than code:

        ```
        caches/<dataset>/colakg-cache/<llm_model>-item.json
        caches/<dataset>/colakg-cache/<llm_model>-user-walkseed-<walk_seed>-split-<split>-fold-<fold>.json
        ```

        where `<llm_model>` is the chat model name (e.g. `qwen3:1.7b` becomes
        `qwen3_1.7b`). Each JSON file stores the target node ids, the LLM responses,
        the system prompt used, the LLM/embedding model names, the walk seed, the
        generation time, and the computer information of the host that produced it;
        the user file additionally stores the split signature and the fold index
        (see below).
    - coLaKG builds user prompts from a random walk over the *training* graph, so
        they are made reproducible with a `walk_seed` model parameter (default `42`).
        The walk seed is part of the **user** cache filename (`-walkseed-42`); item
        prompts do not use the walk, so the item filename stays seed-independent and
        a single item file is reused across walk seeds.
    - *Why the user cache must depend on the split and the fold.* The user prompts
        are random walks over the *disturbed* training graph -- i.e. the graph the
        experiment's **splitting technique** (the `split` block: `test` method and
        parameters, any `validation` split, and the split `seed`) produces. Because
        the splitter only removes *rating* edges, changing the split technique or seed
        changes which rating edges are held out, so the neighbourhood a walk can reach
        -- and therefore the user prompt -- is different for every split. If the user
        cache were keyed on the walk seed alone, running a new split would silently
        reuse the previous split's cached user prompts: the embeddings (and hence the
        recommendations) would describe one split's disturbed graph while the training
        and evaluation are measured against another's. That is a **leakage bug** --
        results that look reproducible but are taken from a graph that does not
        correspond to the split being evaluated -- and it is especially dangerous
        because it is invisible: no error is raised, the cached run just skips the LLM
        calls. This is the reason the user cache is *required* to be split-aware.
        The same hazard exists *within* a k-fold split: each fold yields a
        **different** disturbed graph but an **identical** split-signature token
        (the signature describes the *technique* and seed, not the specific fold),
        so two folds would otherwise collide on one user file and leak across folds.
        The fold index is therefore part of the key as well. Mechanically, the split
        signature -- the sanitized JSON of `{seed, test, validation}` -- and the
        1-based fold index are appended to the user filename as `-split-<split>` and
        `-fold-<fold>` (a single-split method records `fold-1`), so a different split
        *or* fold points at a different (empty) file and its user prompts are
        regenerated; the old file is left untouched.
        **The item cache is intentionally *not* split- or fold-dependent**: item
        prompts read only item-property edges, which the splitter never touches, so
        one item file is reused across splits and folds. Changing the split technique,
        seed, or fold therefore regenerates only the user cache, leaving the item
        cache stable.
    - *Recovering the cache.* The cache is recovered automatically, keyed by the LLM
        model and target type (and, for users, the walk seed *and* the split
        signature *and* the fold). To reuse a previous run's responses: keep the same
        `dataset`, `model_name`, `item_system_prompt`/`user_system_prompt`,
        `walk_seed`, **the `split` block**, **and the fold** -- the run will load the
        matching `colakg-cache` file and skip the LLM calls. The user cache path is
        `caches/<dataset>/colakg-cache/<llm_model>-user-walkseed-<walk_seed>-split-<split>-fold-<fold>.json`,
        so **changing the walk seed, the split, or the fold selects a different
        (empty) cache**, forcing a fresh user generation; the old cache's file is left
        untouched. `walk_seed`, the split signature, and the fold index are also
        stored in the JSON and re-checked on load as defensive guards.
    - *Embedding cache.* The embedding of a description depends only on the
      embedding model and the response text, so the vectors are cached on disk
      under the sha256 of each input text --
      `caches/<dataset>/colakg-cache/<emb_model>-embeddings.json` -- and reused
      across folds and runs: every fold re-embeds the same item responses, and
      with this cache each distinct text is embedded exactly once. A different
      `emb_model_name` points at a different (absent) file.
    - *When the cache is regenerated.* Before every run the cache is checked and
        reused when present. A cached file is reused only when it matches the current
        run; it is regenerated automatically when any of the following holds:
        - `reset_cache: True` is set in the model `config` block,
        - the cache file does not exist,
        - the stored **system prompt no longer matches** the current one (this always
          forces a re-cache, ignoring `reset_cache`),
        - the **walk seed no longer matches** for the user cache (a different
          `walk_seed` points at a different, absent file),
        - the **split signature no longer matches** for the user cache (a different
          split technique or seed points at a different, absent file),
        - the **fold no longer matches** for the user cache (a different fold points
          at a different, absent file), or
        - the cache does not cover the nodes the run will request (e.g. a previously
          limited run followed by a full run); in this case only the missing nodes
          are generated and merged back into the existing cache.
    - The random-walk seed is also used by **deepwalk_based** (`seed`, default
      `42`), which seeds its random walks (and Word2Vec) so the sampled walks and
      embeddings are reproducible run-to-run.

## Pre-processing Methods

Those are the currently supported pre-processing methods:
* Binarize ratings.
* Filtering by k-core
* No preprocessing.

They are configured through the `preprocess` directive of the experiment config file, an ordered list of methods applied to the dataset before the splitting step. Each entry specifies the `method` name and its `parameters`. See the [configuration file documentation](./config.md) for the syntax and examples.

### binarize
- Binarizes user ratings: each rating greater than or equal to `threshold` becomes `1` (positive), and the rest become `0` (negative).
  - Main parameters
    - `threshold`: rating value used as the boundary between positive and negative ratings (ratings `>= threshold` are binarized to `1`).

### filter_kcore
- Filters the graph by k-core: nodes connected to fewer than `k` edges are removed, for `iterations` iterations (the loop stops early when an iteration removes no nodes).
  - Main parameters
    - `k`: minimum number of edges a node must have to be kept.
    - `iterations`: number of filtering iterations (default `1`).
    - `target`: type of node to filter, `user` or `item`.
    - `n_workers`: (optional) number of worker processes used for the degree scan of each iteration (default: a quarter of the available CPU cores). The graph is shared with the workers copy-on-write and never duplicated, so the memory footprint does not grow, and the filtered graph is identical for any worker count.

### none
- No-op method: applies nothing to the graph. Useful as an explicit placeholder when the `preprocess` directive is kept in the configuration but pre-processing should be skipped.
  - Takes no parameters.

## Splitting Methods

Currently the supported Splitting methods are:
* Random by Ratio
* Timestamp by Ratio
* Fixed Timestamp
* K-Fold

They are configured through the `split` directive of the experiment config file, which specifies a `seed` for reproducibility, a mandatory `test` split, and an optional `validation` split. Each split selects a `method` and its parameters. See the [configuration file documentation](./config.md) for the syntax and examples.

The parameters of each splitting method:

* `random_by_ratio`: `p`, the test set proportion, and `level`, either **global** (a fraction of all ratings) or **user** (a fraction of each user's ratings). Both are mandatory.
* `timestamp_by_ratio`: same parameters as `random_by_ratio`; the test split holds out the most recent ratings by timestamp, so the ratings file must have a `timestamp` column.
* `fixed_timestamp`: `timestamp`, the only parameter; all ratings with a timestamp greater than this value go to the test split.
* `k_fold`: `k`, the number of folds (at least 2), and `level`, either **global** or **user**. The experiment runs one fold per iteration, and this method does not support a `validation` split.

## Evaluation Metrics

Those are the already implemented metrics:
* MAP@k
* nDCG@k
* Precision@k
* Recall@k
* F-score@k

## Chart Generation

Currently the supported charts are:

| Chart |
|-------|
|[CD-Diagram](https://github.com/hfawaz/cd-diagram)|