# Overall Results
Here we present the average and standard deviation results of the current benchmark version. We also point to the corresponding `.yml` configuration file used for each configuration so that users can consistently reproduce experiments or build new configurations based on one of them.

## ml-100k

Experiment ran using the MovieLens-100k dataset with the following presented models and their configurations. The complete configuration can be found in `config_files/movielens/run_ml-100k.yml` and `config_files/gnns/run_gnns.yml`:

- Summarized results from `experiment_results/fixed_db16_runs/ml-100k.csv`, `experiment_results/fixed_db16_runs/ml-100k_e2rec.csv`, `experiment_results/fixed_db16_runs/ml-100k_gnns.csv`, `experiment_results/fixed_db16_runs/ml-100k_newtrans.csv`, `experiment_results/gnns/ml-100k.csv` and `experiment_results/colakg/ml-100k_qwen.csv`:

| Model | MAP@10 | nDCG@10 |
|---|---|---|
|Node2Vec based model + cosine similarity;q=1.0;p=1.0;embedding_size=64|.0993 ± .0034|.1766 ± .0043|
|Node2Vec based model + cosine similarity;q=0.6;p=0.8;embedding_size=64|.0973 ± .0039|.1748 ± .0064|
|TransE based model + cosine similarity;embedding_dim=150;scoring_fct_norm=1;entity_initializer=None;relation_initializer=None;relation_constrainer=None;regularizer=None;epochs=25;seed=42;triples=ratings|.0032 ± .0003|.0077 ± .0004|
|TransH based model + cosine similarity;embedding_dim=150;scoring_fct_norm=2;entity_initializer=None;relation_initializer=None;relation_regularizer=None;epochs=25;seed=42;triples=ratings|.0009 ± .0003|.0023 ± .0004|
|TransR based model + cosine similarity;embedding_dim=150;relation_dim=90;scoring_fct_norm=2;entity_initializer=None;entity_constrainer=None;relation_initializer=None;relation_constrainer=None;epochs=25;seed=42;triples=all|.0029 ± .0003|.0070 ± .0006|
|TransD based model + cosine similarity;embedding_dim=150;relation_dim=None;entity_initializer=None;entity_constrainer=None;relation_initializer=None;relation_constrainer=None;epochs=25;seed=42;triples=ratings|.0047 ± .0003|.0113 ± .0005|
|TuckER based model + cosine similarity;embedding_dim=200;relation_dim=None;dropout_0=0.3;dropout_1=0.4;dropout_2=0.5;apply_batch_normalization=True;relation_initializer=None;core_tensor_initializer=None;epochs=25;seed=42;triples=ratings|.0031 ± .0004|.0074 ± .0005|
|RESCAL based model + cosine similarity;embedding_dim=50;entity_initializer=None;relation_initializer=None;regularizer=None;epochs=25;seed=42;triples=ratings|.0051 ± .0003|.0120 ± .0007|
|DistMult based model + cosine similarity;embedding_dim=50;entity_initializer=None;entity_constrainer=None;relation_initializer=None;regularizer=None;epochs=25;seed=42;triples=all|.0045 ± .0006|.0109 ± .0013|
|ComplEx based model + cosine similarity;embedding_dim=100;entity_initializer=None;relation_initializer=None;regularizer=None;epochs=25;seed=42|.0048 ± .0010|.0113 ± .0015|
|RotatE based model + cosine similarity;embedding_dim=200;entity_initializer=None;relation_initializer=None;relation_constrainer=None;regularizer=None;epochs=25;seed=42;triples=all|.0042 ± .0003|.0103 ± .0007|
|EPHEN based model + cosine similarity;embedding_model=sentence-transformers/all-mpnet-base-v2;embedding_model_kwargs=None;embed_with=movie_title;iterations=30;mi=0.5.|.0017 ± .0003|.0039 ± .0005|
|EPHEN based model + cosine similarity;embedding_model=deepwalk_based;embedding_model_kwargs={'config': {'save_weights': True}, 'parameters': {'walk_len': 10, 'p': 1.0, 'q': 1.0, 'n_walks': 50, 'embedding_size': 64, 'epochs': 1}};embed_with=graph;iterations=30;mi=0.5.|.0985 ± .0041|.1761 ± .0058|
|Entity2Rec;embedding_model=deepwalk_based;embedding_model_kwargs={'config': {'save_weights': True}, 'parameters': {'walk_len': 10, 'p': 1.0, 'q': 1.0, 'n_walks': 50, 'embedding_size': 64, 'epochs': 1}};run_all=False;workers=16;iterations=1;collab_only=False;content_only=False|.0069 ± .0004|.0158 ± .0006|
|BPRMF;embed_size=64;epoch=1000;regs[1e-05, 1e-05, 0.01]|.2897 ± .0073|.3874 ± .0098|
|CFKG;n_layers=3;adj_type=si;adj_uni_type=sum;alg_typebi|.0652 ± .0029|.1227 ± .0034|
|CKE;epoch=1000;kge_size=64;embed_size=64;regs=[1e-05, 1e-05, 0.01];lr=0.0001|.2939 ± .0056|.3898 ± .0067|
|KGAT;n_layers=3;adj_type=si;adj_uni_type=sum;alg_typebi|.2690 ± .0021|.3649 ± .0029|
|TransE based model + cosine similarity;embedding_dim=150;scoring_fct_norm=1;entity_initializer=None;relation_initializer=None;relation_constrainer=None;regularizer=None;epochs=25;seed=42;triples=all|.0033 ± .0004|.0078 ± .0009|
|TransH based model + cosine similarity;embedding_dim=150;scoring_fct_norm=2;entity_initializer=None;relation_initializer=None;relation_regularizer=None;epochs=25;seed=42;triples=all|.0006 ± .0001|.0014 ± .0002|
|TransD based model + cosine similarity;embedding_dim=150;relation_dim=None;entity_initializer=None;entity_constrainer=None;relation_initializer=None;relation_constrainer=None;epochs=25;seed=42;triples=all|.0039 ± .0003|.0096 ± .0005|
|TuckER based model + cosine similarity;embedding_dim=200;relation_dim=None;dropout_0=0.3;dropout_1=0.4;dropout_2=0.5;apply_batch_normalization=True;relation_initializer=None;core_tensor_initializer=None;epochs=25;seed=42;triples=all|.0029 ± .0004|.0073 ± .0010|
|RESCAL based model + cosine similarity;embedding_dim=50;entity_initializer=None;relation_initializer=None;regularizer=None;epochs=25;seed=42;triples=all|.0051 ± .0003|.0119 ± .0007|
|CoLaKG;model=qwen3.8:27b-mlx;emb_model=qwen3-embedding:0.6b;walk_len=10|.3017 ± .0022|.3992 ± .0032|

- Summarized execution time results from `experiment_results/fixed_db16_runs/ml-100k_e2rec_times.csv`, `experiment_results/fixed_db16_runs/ml-100k_gnns_times.csv`, `experiment_results/fixed_db16_runs/ml-100k_newtrans_times.csv` and `experiment_results/fixed_db16_runs/ml-100k_times.csv` (configuration: CPU: AMD EPYC 7502P 32-Core Processor; RAM: 94GB; GPUs: ['NVIDIA A2']):

| Model | Execution Time (s) |
|---|---|
|Entity2Rec;embedding_model=deepwalk_based;embedding_model_kwargs={'config': {'save_weights': True}, 'parameters': {'walk_len': 10, 'p': 1.0, 'q': 1.0, 'n_walks': 50, 'embedding_size': 64, 'epochs': 1}};run_all=False;workers=16;iterations=1;collab_only=False;content_only=False|85130. ± 6731.|
|BPRMF;embed_size=64;epoch=1000;regs[1e-05, 1e-05, 0.01]|2774. ± 460.9|
|CFKG;n_layers=3;adj_type=si;adj_uni_type=sum;alg_typebi|37250. ± 1163.|
|CKE;epoch=1000;kge_size=64;embed_size=64;regs=[1e-05, 1e-05, 0.01];lr=0.0001|3242. ± 266.1|
|KGAT;n_layers=3;adj_type=si;adj_uni_type=sum;alg_typebi|38940. ± 1146.|
|TransE based model + cosine similarity;embedding_dim=150;scoring_fct_norm=1;entity_initializer=None;relation_initializer=None;relation_constrainer=None;regularizer=None;epochs=25;seed=42;triples=all|44.67 ± 1.857|
|TransH based model + cosine similarity;embedding_dim=150;scoring_fct_norm=2;entity_initializer=None;relation_initializer=None;relation_regularizer=None;epochs=25;seed=42;triples=all|75.05 ± 1.358|
|TransR based model + cosine similarity;embedding_dim=150;relation_dim=90;scoring_fct_norm=2;entity_initializer=None;entity_constrainer=None;relation_initializer=None;relation_constrainer=None;epochs=25;seed=42;triples=all|80.28 ± 1.650|
|TransD based model + cosine similarity;embedding_dim=150;relation_dim=None;entity_initializer=None;entity_constrainer=None;relation_initializer=None;relation_constrainer=None;epochs=25;seed=42;triples=all|85.22 ± 1.593|
|TuckER based model + cosine similarity;embedding_dim=200;relation_dim=None;dropout_0=0.3;dropout_1=0.4;dropout_2=0.5;apply_batch_normalization=True;relation_initializer=None;core_tensor_initializer=None;epochs=25;seed=42;triples=all|406.3 ± 1.860|
|RESCAL based model + cosine similarity;embedding_dim=50;entity_initializer=None;relation_initializer=None;regularizer=None;epochs=25;seed=42;triples=all|62.72 ± .8602|
|DistMult based model + cosine similarity;embedding_dim=50;entity_initializer=None;entity_constrainer=None;relation_initializer=None;regularizer=None;epochs=25;seed=42;triples=all|40.42 ± .4423|
|ComplEx based model + cosine similarity;embedding_dim=100;entity_initializer=None;relation_initializer=None;regularizer=None;epochs=25;seed=42|47.17 ± 1.309|
|RotatE based model + cosine similarity;embedding_dim=200;entity_initializer=None;relation_initializer=None;relation_constrainer=None;regularizer=None;epochs=25;seed=42;triples=all|48.14 ± 1.216|
|Node2Vec based model + cosine similarity;q=1.0;p=1.0;embedding_size=64|8.178 ± .1823|
|Node2Vec based model + cosine similarity;q=0.6;p=0.8;embedding_size=64|7.370 ± .6109|
|TransE based model + cosine similarity;embedding_dim=150;scoring_fct_norm=1;entity_initializer=None;relation_initializer=None;relation_constrainer=None;regularizer=None;epochs=25;seed=42;triples=ratings|40.99 ± .3187|
|TransH based model + cosine similarity;embedding_dim=150;scoring_fct_norm=2;entity_initializer=None;relation_initializer=None;relation_regularizer=None;epochs=25;seed=42;triples=ratings|66.84 ± 1.996|
|TransD based model + cosine similarity;embedding_dim=150;relation_dim=None;entity_initializer=None;entity_constrainer=None;relation_initializer=None;relation_constrainer=None;epochs=25;seed=42;triples=ratings|75.79 ± 2.347|
|TuckER based model + cosine similarity;embedding_dim=200;relation_dim=None;dropout_0=0.3;dropout_1=0.4;dropout_2=0.5;apply_batch_normalization=True;relation_initializer=None;core_tensor_initializer=None;epochs=25;seed=42;triples=ratings|382.3 ± 2.905|
|RESCAL based model + cosine similarity;embedding_dim=50;entity_initializer=None;relation_initializer=None;regularizer=None;epochs=25;seed=42;triples=ratings|57.97 ± 2.069|
|EPHEN based model + cosine similarity;embedding_model=sentence-transformers/all-mpnet-base-v2;embedding_model_kwargs=None;embed_with=movie_title;iterations=30;mi=0.5.|66.40 ± .04694|
|EPHEN based model + cosine similarity;embedding_model=deepwalk_based;embedding_model_kwargs={'config': {'save_weights': True}, 'parameters': {'walk_len': 10, 'p': 1.0, 'q': 1.0, 'n_walks': 50, 'embedding_size': 64, 'epochs': 1}};embed_with=graph;iterations=30;mi=0.5.|50.83 ± .6383|

- Summarized execution time results from `experiment_results/colakg/ml-100k_qwen_times.csv` and `experiment_results/gnns/ml-100k_times.csv` (configuration: CPU: Apple M3 Ultra; RAM: 256GB; GPUs: []):

| Model | Execution Time (s) |
|---|---|
|CoLaKG;model=qwen3.8:27b-mlx;emb_model=qwen3-embedding:0.6b;walk_len=10|20400. ± 7720.|
|BPRMF;embed_size=64;epoch=1000;regs[1e-05, 1e-05, 0.01]|1129. ± 292.8|
|CFKG;n_layers=3;adj_type=si;adj_uni_type=sum;alg_typebi|4897. ± 235.0|
|CKE;epoch=1000;kge_size=64;embed_size=64;regs=[1e-05, 1e-05, 0.01];lr=0.0001|1958. ± 498.8|
|KGAT;n_layers=3;adj_type=si;adj_uni_type=sum;alg_typebi|8064. ± 2248.|

## ml-100k_enriched

Experiment ran using the MovieLens-100k dataset with DBpedia enrichment with the following presented models and their configurations. The complete configuration can be found in `config_files/movielens/run_ml-100k_enriched.yml` and `config_files/gnns/run_gnns.yml`:

- Summarized results from `experiment_results/fixed_db16_runs/ml-100k_enriched.csv`, `experiment_results/fixed_db16_runs/ml-100k_enriched_e2rec.csv`, `experiment_results/fixed_db16_runs/ml-100k_enriched_gnns.csv` and `experiment_results/fixed_db16_runs/ml-100k_enriched_newtrans.csv`:

| Model | MAP@10 | nDCG@10 |
|---|---|---|
|Node2Vec based model + cosine similarity;q=1.0;p=1.0;embedding_size=64|.1439 ± .0015|.2349 ± .0019|
|Node2Vec based model + cosine similarity;q=0.6;p=0.8;embedding_size=64|.1433 ± .0033|.2329 ± .0037|
|TransE based model + cosine similarity;embedding_dim=150;scoring_fct_norm=1;entity_initializer=None;relation_initializer=None;relation_constrainer=None;regularizer=None;epochs=25;seed=42;triples=ratings|.0033 ± .0002|.0082 ± .0003|
|TransH based model + cosine similarity;embedding_dim=150;scoring_fct_norm=2;entity_initializer=None;relation_initializer=None;relation_regularizer=None;epochs=25;seed=42;triples=ratings|.0007 ± .0002|.0018 ± .0002|
|TransR based model + cosine similarity;embedding_dim=150;relation_dim=90;scoring_fct_norm=2;entity_initializer=None;entity_constrainer=None;relation_initializer=None;relation_constrainer=None;epochs=25;seed=42;triples=all|.0022 ± .0004|.0058 ± .0009|
|TransD based model + cosine similarity;embedding_dim=150;relation_dim=None;entity_initializer=None;entity_constrainer=None;relation_initializer=None;relation_constrainer=None;epochs=25;seed=42;triples=ratings|.0044 ± .0003|.0106 ± .0003|
|TuckER based model + cosine similarity;embedding_dim=200;relation_dim=None;dropout_0=0.3;dropout_1=0.4;dropout_2=0.5;apply_batch_normalization=True;relation_initializer=None;core_tensor_initializer=None;epochs=25;seed=42;triples=ratings|.0029 ± .0005|.0070 ± .0009|
|RESCAL based model + cosine similarity;embedding_dim=50;entity_initializer=None;relation_initializer=None;regularizer=None;epochs=25;seed=42;triples=ratings|.0050 ± .0004|.0122 ± .0008|
|DistMult based model + cosine similarity;embedding_dim=50;entity_initializer=None;entity_constrainer=None;relation_initializer=None;regularizer=None;epochs=25;seed=42;triples=all|.0033 ± .0008|.0081 ± .0018|
|ComplEx based model + cosine similarity;embedding_dim=100;entity_initializer=None;relation_initializer=None;regularizer=None;epochs=25;seed=42|.0046 ± .0005|.0112 ± .0008|
|RotatE based model + cosine similarity;embedding_dim=200;entity_initializer=None;relation_initializer=None;relation_constrainer=None;regularizer=None;epochs=25;seed=42;triples=all|.0045 ± .0003|.0108 ± .0008|
|EPHEN based model + cosine similarity;embedding_model=sentence-transformers/all-mpnet-base-v2;embedding_model_kwargs=None;embed_with=abstract;iterations=30;mi=0.5.|.0046 ± .0003|.0107 ± .0005|
|EPHEN based model + cosine similarity;embedding_model=deepwalk_based;embedding_model_kwargs={'config': {'save_weights': True}, 'parameters': {'walk_len': 10, 'p': 1.0, 'q': 1.0, 'n_walks': 50, 'embedding_size': 64, 'epochs': 1}};embed_with=graph;iterations=30;mi=0.5.|.1442 ± .0022|.2350 ± .0019|
|Entity2Rec;embedding_model=deepwalk_based;embedding_model_kwargs={'config': {'save_weights': True}, 'parameters': {'walk_len': 10, 'p': 1.0, 'q': 1.0, 'n_walks': 50, 'embedding_size': 64, 'epochs': 1}};run_all=False;workers=16;iterations=1;collab_only=False;content_only=False|.0056 ± .0013|.0136 ± .0028|
|BPRMF;embed_size=64;epoch=1000;regs[1e-05, 1e-05, 0.01]|.2887 ± .0036|.3852 ± .0049|
|CFKG;n_layers=3;adj_type=si;adj_uni_type=sum;alg_typebi|.0410 ± .0106|.0834 ± .0174|
|CKE;epoch=1000;kge_size=64;embed_size=64;regs=[1e-05, 1e-05, 0.01];lr=0.0001|.2915 ± .0048|.3880 ± .0068|
|KGAT;n_layers=3;adj_type=si;adj_uni_type=sum;alg_typebi|.2740 ± .0030|.3707 ± .0034|
|TransE based model + cosine similarity;embedding_dim=150;scoring_fct_norm=1;entity_initializer=None;relation_initializer=None;relation_constrainer=None;regularizer=None;epochs=25;seed=42;triples=all|.0032 ± .0002|.0082 ± .0007|
|TransH based model + cosine similarity;embedding_dim=150;scoring_fct_norm=2;entity_initializer=None;relation_initializer=None;relation_regularizer=None;epochs=25;seed=42;triples=all|.0003 ± .0002|.0006 ± .0004|
|TransD based model + cosine similarity;embedding_dim=150;relation_dim=None;entity_initializer=None;entity_constrainer=None;relation_initializer=None;relation_constrainer=None;epochs=25;seed=42;triples=all|.0043 ± .0007|.0100 ± .0012|
|TuckER based model + cosine similarity;embedding_dim=200;relation_dim=None;dropout_0=0.3;dropout_1=0.4;dropout_2=0.5;apply_batch_normalization=True;relation_initializer=None;core_tensor_initializer=None;epochs=25;seed=42;triples=all|.0024 ± .0004|.0058 ± .0009|
|RESCAL based model + cosine similarity;embedding_dim=50;entity_initializer=None;relation_initializer=None;regularizer=None;epochs=25;seed=42;triples=all|.0065 ± .0008|.0146 ± .0020|

- Summarized execution time results from `experiment_results/fixed_db16_runs/ml-100k_enriched_e2rec_times.csv`, `experiment_results/fixed_db16_runs/ml-100k_enriched_gnns_times.csv`, `experiment_results/fixed_db16_runs/ml-100k_enriched_newtrans_times.csv` and `experiment_results/fixed_db16_runs/ml-100k_enriched_times.csv` (configuration: CPU: AMD EPYC 7502P 32-Core Processor; RAM: 94GB; GPUs: ['NVIDIA A2']):

| Model | Execution Time (s) |
|---|---|
|Entity2Rec;embedding_model=deepwalk_based;embedding_model_kwargs={'config': {'save_weights': True}, 'parameters': {'walk_len': 10, 'p': 1.0, 'q': 1.0, 'n_walks': 50, 'embedding_size': 64, 'epochs': 1}};run_all=False;workers=16;iterations=1;collab_only=False;content_only=False|78950. ± 2455.|
|BPRMF;embed_size=64;epoch=1000;regs[1e-05, 1e-05, 0.01]|7498. ± 1095.|
|CFKG;n_layers=3;adj_type=si;adj_uni_type=sum;alg_typebi|54690. ± 1834.|
|CKE;epoch=1000;kge_size=64;embed_size=64;regs=[1e-05, 1e-05, 0.01];lr=0.0001|9050. ± 527.7|
|KGAT;n_layers=3;adj_type=si;adj_uni_type=sum;alg_typebi|52120. ± 4862.|
|TransE based model + cosine similarity;embedding_dim=150;scoring_fct_norm=1;entity_initializer=None;relation_initializer=None;relation_constrainer=None;regularizer=None;epochs=25;seed=42;triples=all|59.02 ± .9766|
|TransH based model + cosine similarity;embedding_dim=150;scoring_fct_norm=2;entity_initializer=None;relation_initializer=None;relation_regularizer=None;epochs=25;seed=42;triples=all|99.38 ± 1.346|
|TransR based model + cosine similarity;embedding_dim=150;relation_dim=90;scoring_fct_norm=2;entity_initializer=None;entity_constrainer=None;relation_initializer=None;relation_constrainer=None;epochs=25;seed=42;triples=all|114.5 ± 2.011|
|TransD based model + cosine similarity;embedding_dim=150;relation_dim=None;entity_initializer=None;entity_constrainer=None;relation_initializer=None;relation_constrainer=None;epochs=25;seed=42;triples=all|130.1 ± 1.690|
|TuckER based model + cosine similarity;embedding_dim=200;relation_dim=None;dropout_0=0.3;dropout_1=0.4;dropout_2=0.5;apply_batch_normalization=True;relation_initializer=None;core_tensor_initializer=None;epochs=25;seed=42;triples=all|551.8 ± 3.007|
|RESCAL based model + cosine similarity;embedding_dim=50;entity_initializer=None;relation_initializer=None;regularizer=None;epochs=25;seed=42;triples=all|79.69 ± 1.756|
|DistMult based model + cosine similarity;embedding_dim=50;entity_initializer=None;entity_constrainer=None;relation_initializer=None;regularizer=None;epochs=25;seed=42;triples=all|51.69 ± 1.878|
|ComplEx based model + cosine similarity;embedding_dim=100;entity_initializer=None;relation_initializer=None;regularizer=None;epochs=25;seed=42|67.60 ± 1.349|
|RotatE based model + cosine similarity;embedding_dim=200;entity_initializer=None;relation_initializer=None;relation_constrainer=None;regularizer=None;epochs=25;seed=42;triples=all|85.59 ± 1.449|
|Node2Vec based model + cosine similarity;q=1.0;p=1.0;embedding_size=64|21.69 ± .2804|
|Node2Vec based model + cosine similarity;q=0.6;p=0.8;embedding_size=64|21.95 ± .6008|
|TransE based model + cosine similarity;embedding_dim=150;scoring_fct_norm=1;entity_initializer=None;relation_initializer=None;relation_constrainer=None;regularizer=None;epochs=25;seed=42;triples=ratings|42.86 ± .8906|
|TransH based model + cosine similarity;embedding_dim=150;scoring_fct_norm=2;entity_initializer=None;relation_initializer=None;relation_regularizer=None;epochs=25;seed=42;triples=ratings|71.26 ± 1.692|
|TransD based model + cosine similarity;embedding_dim=150;relation_dim=None;entity_initializer=None;entity_constrainer=None;relation_initializer=None;relation_constrainer=None;epochs=25;seed=42;triples=ratings|80.22 ± .9842|
|TuckER based model + cosine similarity;embedding_dim=200;relation_dim=None;dropout_0=0.3;dropout_1=0.4;dropout_2=0.5;apply_batch_normalization=True;relation_initializer=None;core_tensor_initializer=None;epochs=25;seed=42;triples=ratings|384.1 ± 2.356|
|RESCAL based model + cosine similarity;embedding_dim=50;entity_initializer=None;relation_initializer=None;regularizer=None;epochs=25;seed=42;triples=ratings|62.31 ± .6928|
|EPHEN based model + cosine similarity;embedding_model=sentence-transformers/all-mpnet-base-v2;embedding_model_kwargs=None;embed_with=abstract;iterations=30;mi=0.5.|108.0 ± 1.952|
|EPHEN based model + cosine similarity;embedding_model=deepwalk_based;embedding_model_kwargs={'config': {'save_weights': True}, 'parameters': {'walk_len': 10, 'p': 1.0, 'q': 1.0, 'n_walks': 50, 'embedding_size': 64, 'epochs': 1}};embed_with=graph;iterations=30;mi=0.5.|85.93 ± .7969|

## ml-1m

Experiment ran using the MovieLens-1m dataset with the following presented models and their configurations. The complete configuration can be found in `config_files/movielens/run_ml-1m.yml` and `config_files/gnns/run_gnns.yml`:

- Summarized results from `experiment_results/fixed_db16_runs/ml-1m.csv`, `experiment_results/fixed_db16_runs/ml-1m_bPRMF.csv`, `experiment_results/fixed_db16_runs/ml-1m_cFKG.csv`, `experiment_results/fixed_db16_runs/ml-1m_cKE.csv`, `experiment_results/fixed_db16_runs/ml-1m_kGAT.csv` and `experiment_results/fixed_db16_runs/ml-1m_newtrans.csv`:

| Model | MAP@10 | nDCG@10 |
|---|---|---|
|Node2Vec based model + cosine similarity;q=1.0;p=1.0;embedding_size=64|.0846 ± .0017|.1449 ± .0024|
|Node2Vec based model + cosine similarity;q=0.6;p=0.8;embedding_size=64|.0846 ± .0010|.1454 ± .0011|
|TransE based model + cosine similarity;embedding_dim=150;scoring_fct_norm=1;entity_initializer=None;relation_initializer=None;relation_constrainer=None;regularizer=None;epochs=25;seed=42;triples=ratings|.0026 ± .0001|.0063 ± .0003|
|TransH based model + cosine similarity;embedding_dim=150;scoring_fct_norm=2;entity_initializer=None;relation_initializer=None;relation_regularizer=None;epochs=25;seed=42;triples=ratings|.0009 ± .0001|.0021 ± .0001|
|TransR based model + cosine similarity;embedding_dim=150;relation_dim=90;scoring_fct_norm=2;entity_initializer=None;entity_constrainer=None;relation_initializer=None;relation_constrainer=None;epochs=25;seed=42;triples=all|.0007 ± .0001|.0016 ± .0002|
|TransD based model + cosine similarity;embedding_dim=150;relation_dim=None;entity_initializer=None;entity_constrainer=None;relation_initializer=None;relation_constrainer=None;epochs=25;seed=42;triples=ratings|.0014 ± .0001|.0036 ± .0003|
|TuckER based model + cosine similarity;embedding_dim=200;relation_dim=None;dropout_0=0.3;dropout_1=0.4;dropout_2=0.5;apply_batch_normalization=True;relation_initializer=None;core_tensor_initializer=None;epochs=25;seed=42;triples=ratings|.0002 ± .0000|.0003 ± .0001|
|RESCAL based model + cosine similarity;embedding_dim=50;entity_initializer=None;relation_initializer=None;regularizer=None;epochs=25;seed=42;triples=ratings|.0050 ± .0001|.0115 ± .0001|
|DistMult based model + cosine similarity;embedding_dim=50;entity_initializer=None;entity_constrainer=None;relation_initializer=None;regularizer=None;epochs=25;seed=42;triples=all|.0010 ± .0002|.0025 ± .0005|
|ComplEx based model + cosine similarity;embedding_dim=100;entity_initializer=None;relation_initializer=None;regularizer=None;epochs=25;seed=42|.0012 ± .0004|.0030 ± .0011|
|RotatE based model + cosine similarity;embedding_dim=200;entity_initializer=None;relation_initializer=None;relation_constrainer=None;regularizer=None;epochs=25;seed=42;triples=all|.0025 ± .0001|.0062 ± .0004|
|EPHEN based model + cosine similarity;embedding_model=sentence-transformers/all-mpnet-base-v2;embedding_model_kwargs=None;embed_with=movie_title;iterations=30;mi=0.5.|.0028 ± .0002|.0068 ± .0006|
|EPHEN based model + cosine similarity;embedding_model=deepwalk_based;embedding_model_kwargs={'config': {'save_weights': True}, 'parameters': {'walk_len': 10, 'p': 1.0, 'q': 1.0, 'n_walks': 50, 'embedding_size': 64, 'epochs': 1}};embed_with=graph;iterations=30;mi=0.5.|.0843 ± .0012|.1445 ± .0017|
|BPRMF;embed_size=64;epoch=1000;regs[1e-05, 1e-05, 0.01]|.0794 ± .0013|.1075 ± .0018|
|CFKG;n_layers=3;adj_type=si;adj_uni_type=sum;alg_typebi|.0310 ± .0005|.0521 ± .0006|
|CKE;epoch=1000;kge_size=64;embed_size=64;regs=[1e-05, 1e-05, 0.01];lr=0.0001|.0798 ± .0008|.1077 ± .0011|
|KGAT;n_layers=3;adj_type=si;adj_uni_type=sum;alg_typebi|.0646 ± .0005|.0902 ± .0004|
|TransE based model + cosine similarity;embedding_dim=150;scoring_fct_norm=1;entity_initializer=None;relation_initializer=None;relation_constrainer=None;regularizer=None;epochs=25;seed=42;triples=all|.0021 ± .0002|.0050 ± .0003|
|TransH based model + cosine similarity;embedding_dim=150;scoring_fct_norm=2;entity_initializer=None;relation_initializer=None;relation_regularizer=None;epochs=25;seed=42;triples=all|.0006 ± .0001|.0015 ± .0002|
|TransD based model + cosine similarity;embedding_dim=150;relation_dim=None;entity_initializer=None;entity_constrainer=None;relation_initializer=None;relation_constrainer=None;epochs=25;seed=42;triples=all|.0016 ± .0001|.0043 ± .0002|
|TuckER based model + cosine similarity;embedding_dim=200;relation_dim=None;dropout_0=0.3;dropout_1=0.4;dropout_2=0.5;apply_batch_normalization=True;relation_initializer=None;core_tensor_initializer=None;epochs=25;seed=42;triples=all|.0001 ± .0001|.0003 ± .0001|
|RESCAL based model + cosine similarity;embedding_dim=50;entity_initializer=None;relation_initializer=None;regularizer=None;epochs=25;seed=42;triples=all|.0052 ± .0001|.0120 ± .0004|

- Summarized execution time results from `experiment_results/fixed_db16_runs/ml-1m_bPRMF_times.csv`, `experiment_results/fixed_db16_runs/ml-1m_cFKG_times.csv`, `experiment_results/fixed_db16_runs/ml-1m_cKE_times.csv` and `experiment_results/fixed_db16_runs/ml-1m_kGAT_times.csv` (configuration: CPU: Apple M3 Ultra; RAM: 256GB; GPUs: []):

| Model | Execution Time (s) |
|---|---|
|BPRMF;embed_size=64;epoch=1000;regs[1e-05, 1e-05, 0.01]|13310. ± 287.8|
|CFKG;n_layers=3;adj_type=si;adj_uni_type=sum;alg_typebi|44420. ± 1019.|
|CKE;epoch=1000;kge_size=64;embed_size=64;regs=[1e-05, 1e-05, 0.01];lr=0.0001|22650. ± 500.8|
|KGAT;n_layers=3;adj_type=si;adj_uni_type=sum;alg_typebi|111300. ± 2031.|

- Summarized execution time results from `experiment_results/fixed_db16_runs/ml-1m_newtrans_times.csv` and `experiment_results/fixed_db16_runs/ml-1m_times.csv` (configuration: CPU: AMD EPYC 7502P 32-Core Processor; RAM: 94GB; GPUs: ['NVIDIA A2']):

| Model | Execution Time (s) |
|---|---|
|TransE based model + cosine similarity;embedding_dim=150;scoring_fct_norm=1;entity_initializer=None;relation_initializer=None;relation_constrainer=None;regularizer=None;epochs=25;seed=42;triples=all|469.4 ± 8.733|
|TransH based model + cosine similarity;embedding_dim=150;scoring_fct_norm=2;entity_initializer=None;relation_initializer=None;relation_regularizer=None;epochs=25;seed=42;triples=all|742.5 ± 10.40|
|TransR based model + cosine similarity;embedding_dim=150;relation_dim=90;scoring_fct_norm=2;entity_initializer=None;entity_constrainer=None;relation_initializer=None;relation_constrainer=None;epochs=25;seed=42;triples=all|868.3 ± 8.212|
|TransD based model + cosine similarity;embedding_dim=150;relation_dim=None;entity_initializer=None;entity_constrainer=None;relation_initializer=None;relation_constrainer=None;epochs=25;seed=42;triples=all|1023. ± 9.691|
|TuckER based model + cosine similarity;embedding_dim=200;relation_dim=None;dropout_0=0.3;dropout_1=0.4;dropout_2=0.5;apply_batch_normalization=True;relation_initializer=None;core_tensor_initializer=None;epochs=25;seed=42;triples=all|4088. ± 41.79|
|RESCAL based model + cosine similarity;embedding_dim=50;entity_initializer=None;relation_initializer=None;regularizer=None;epochs=25;seed=42;triples=all|607.0 ± 9.267|
|DistMult based model + cosine similarity;embedding_dim=50;entity_initializer=None;entity_constrainer=None;relation_initializer=None;regularizer=None;epochs=25;seed=42;triples=all|401.7 ± 9.319|
|ComplEx based model + cosine similarity;embedding_dim=100;entity_initializer=None;relation_initializer=None;regularizer=None;epochs=25;seed=42|532.7 ± 9.879|
|RotatE based model + cosine similarity;embedding_dim=200;entity_initializer=None;relation_initializer=None;relation_constrainer=None;regularizer=None;epochs=25;seed=42;triples=all|691.5 ± 13.18|
|Node2Vec based model + cosine similarity;q=1.0;p=1.0;embedding_size=64|31.10 ± .2524|
|Node2Vec based model + cosine similarity;q=0.6;p=0.8;embedding_size=64|33.11 ± 2.733|
|TransE based model + cosine similarity;embedding_dim=150;scoring_fct_norm=1;entity_initializer=None;relation_initializer=None;relation_constrainer=None;regularizer=None;epochs=25;seed=42;triples=ratings|423.6 ± 17.24|
|TransH based model + cosine similarity;embedding_dim=150;scoring_fct_norm=2;entity_initializer=None;relation_initializer=None;relation_regularizer=None;epochs=25;seed=42;triples=ratings|715.0 ± 15.18|
|TransD based model + cosine similarity;embedding_dim=150;relation_dim=None;entity_initializer=None;entity_constrainer=None;relation_initializer=None;relation_constrainer=None;epochs=25;seed=42;triples=ratings|858.0 ± 16.76|
|TuckER based model + cosine similarity;embedding_dim=200;relation_dim=None;dropout_0=0.3;dropout_1=0.4;dropout_2=0.5;apply_batch_normalization=True;relation_initializer=None;core_tensor_initializer=None;epochs=25;seed=42;triples=ratings|3888. ± 29.29|
|RESCAL based model + cosine similarity;embedding_dim=50;entity_initializer=None;relation_initializer=None;regularizer=None;epochs=25;seed=42;triples=ratings|588.1 ± 22.05|
|EPHEN based model + cosine similarity;embedding_model=sentence-transformers/all-mpnet-base-v2;embedding_model_kwargs=None;embed_with=movie_title;iterations=30;mi=0.5.|499.3 ± 8.566|
|EPHEN based model + cosine similarity;embedding_model=deepwalk_based;embedding_model_kwargs={'config': {'save_weights': True}, 'parameters': {'walk_len': 10, 'p': 1.0, 'q': 1.0, 'n_walks': 50, 'embedding_size': 64, 'epochs': 1}};embed_with=graph;iterations=30;mi=0.5.|451.9 ± 6.538|

## ml-1m_enriched

Experiment ran using the MovieLens-1m dataset with DBpedia enrichment with the following presented models and their configurations. The complete configuration can be found in `config_files/movielens/run_ml-1m_enriched.yml` and `config_files/gnns/run_gnns.yml`:

- Summarized results from `experiment_results/fixed_db16_runs/ml-1m_enriched.csv`, `experiment_results/fixed_db16_runs/ml-1m_enriched_bPRMF.csv`, `experiment_results/fixed_db16_runs/ml-1m_enriched_cFKG.csv`, `experiment_results/fixed_db16_runs/ml-1m_enriched_cKE.csv`, `experiment_results/fixed_db16_runs/ml-1m_enriched_kGAT.csv` and `experiment_results/fixed_db16_runs/ml-1m_enriched_newtrans.csv`:

| Model | MAP@10 | nDCG@10 |
|---|---|---|
|Node2Vec based model + cosine similarity;q=1.0;p=1.0;embedding_size=64|.1255 ± .0018|.1961 ± .0026|
|Node2Vec based model + cosine similarity;q=0.6;p=0.8;embedding_size=64|.1253 ± .0042|.1957 ± .0048|
|TransE based model + cosine similarity;embedding_dim=150;scoring_fct_norm=1;entity_initializer=None;relation_initializer=None;relation_constrainer=None;regularizer=None;epochs=25;seed=42;triples=ratings|.0027 ± .0002|.0065 ± .0005|
|TransH based model + cosine similarity;embedding_dim=150;scoring_fct_norm=2;entity_initializer=None;relation_initializer=None;relation_regularizer=None;epochs=25;seed=42;triples=ratings|.0010 ± .0001|.0023 ± .0001|
|TransR based model + cosine similarity;embedding_dim=150;relation_dim=90;scoring_fct_norm=2;entity_initializer=None;entity_constrainer=None;relation_initializer=None;relation_constrainer=None;epochs=25;seed=42;triples=all|.0005 ± .0001|.0013 ± .0002|
|TransD based model + cosine similarity;embedding_dim=150;relation_dim=None;entity_initializer=None;entity_constrainer=None;relation_initializer=None;relation_constrainer=None;epochs=25;seed=42;triples=ratings|.0015 ± .0001|.0037 ± .0002|
|TuckER based model + cosine similarity;embedding_dim=200;relation_dim=None;dropout_0=0.3;dropout_1=0.4;dropout_2=0.5;apply_batch_normalization=True;relation_initializer=None;core_tensor_initializer=None;epochs=25;seed=42;triples=ratings|.0002 ± .0000|.0004 ± .0001|
|RESCAL based model + cosine similarity;embedding_dim=50;entity_initializer=None;relation_initializer=None;regularizer=None;epochs=25;seed=42;triples=ratings|.0051 ± .0001|.0116 ± .0003|
|DistMult based model + cosine similarity;embedding_dim=50;entity_initializer=None;entity_constrainer=None;relation_initializer=None;regularizer=None;epochs=25;seed=42;triples=all|.0027 ± .0002|.0066 ± .0005|
|ComplEx based model + cosine similarity;embedding_dim=100;entity_initializer=None;relation_initializer=None;regularizer=None;epochs=25;seed=42|.0009 ± .0002|.0024 ± .0006|
|RotatE based model + cosine similarity;embedding_dim=200;entity_initializer=None;relation_initializer=None;relation_constrainer=None;regularizer=None;epochs=25;seed=42;triples=all|.0024 ± .0001|.0058 ± .0002|
|EPHEN based model + cosine similarity;embedding_model=sentence-transformers/all-mpnet-base-v2;embedding_model_kwargs=None;embed_with=abstract;iterations=30;mi=0.5.|.0019 ± .0003|.0044 ± .0004|
|EPHEN based model + cosine similarity;embedding_model=deepwalk_based;embedding_model_kwargs={'config': {'save_weights': True}, 'parameters': {'walk_len': 10, 'p': 1.0, 'q': 1.0, 'n_walks': 50, 'embedding_size': 64, 'epochs': 1}};embed_with=graph;iterations=30;mi=0.5.|.1252 ± .0017|.1964 ± .0020|
|BPRMF;embed_size=64;epoch=1000;regs[1e-05, 1e-05, 0.01]|.0803 ± .0011|.1079 ± .0011|
|CFKG;n_layers=3;adj_type=si;adj_uni_type=sum;alg_typebi|.0300 ± .0005|.0505 ± .0007|
|CKE;epoch=1000;kge_size=64;embed_size=64;regs=[1e-05, 1e-05, 0.01];lr=0.0001|.0804 ± .0006|.1078 ± .0008|
|KGAT;n_layers=3;adj_type=si;adj_uni_type=sum;alg_typebi|.0626 ± .0004|.0881 ± .0007|
|TransE based model + cosine similarity;embedding_dim=150;scoring_fct_norm=1;entity_initializer=None;relation_initializer=None;relation_constrainer=None;regularizer=None;epochs=25;seed=42;triples=all|.0018 ± .0001|.0042 ± .0003|
|TransH based model + cosine similarity;embedding_dim=150;scoring_fct_norm=2;entity_initializer=None;relation_initializer=None;relation_regularizer=None;epochs=25;seed=42;triples=all|.0002 ± .0000|.0004 ± .0001|
|TransD based model + cosine similarity;embedding_dim=150;relation_dim=None;entity_initializer=None;entity_constrainer=None;relation_initializer=None;relation_constrainer=None;epochs=25;seed=42;triples=all|.0016 ± .0001|.0042 ± .0001|
|TuckER based model + cosine similarity;embedding_dim=200;relation_dim=None;dropout_0=0.3;dropout_1=0.4;dropout_2=0.5;apply_batch_normalization=True;relation_initializer=None;core_tensor_initializer=None;epochs=25;seed=42;triples=all|.0010 ± .0003|.0029 ± .0007|
|RESCAL based model + cosine similarity;embedding_dim=50;entity_initializer=None;relation_initializer=None;regularizer=None;epochs=25;seed=42;triples=all|.0055 ± .0002|.0124 ± .0004|

- Summarized execution time results from `experiment_results/fixed_db16_runs/ml-1m_enriched_bPRMF_times.csv`, `experiment_results/fixed_db16_runs/ml-1m_enriched_cFKG_times.csv`, `experiment_results/fixed_db16_runs/ml-1m_enriched_cKE_times.csv` and `experiment_results/fixed_db16_runs/ml-1m_enriched_kGAT_times.csv` (configuration: CPU: Apple M3 Ultra; RAM: 256GB; GPUs: []):

| Model | Execution Time (s) |
|---|---|
|BPRMF;embed_size=64;epoch=1000;regs[1e-05, 1e-05, 0.01]|13910. ± 230.0|
|CFKG;n_layers=3;adj_type=si;adj_uni_type=sum;alg_typebi|43210. ± 772.5|
|CKE;epoch=1000;kge_size=64;embed_size=64;regs=[1e-05, 1e-05, 0.01];lr=0.0001|24350. ± 416.1|
|KGAT;n_layers=3;adj_type=si;adj_uni_type=sum;alg_typebi|149700. ± 6930.|

- Summarized execution time results from `experiment_results/fixed_db16_runs/ml-1m_enriched_newtrans_times.csv` and `experiment_results/fixed_db16_runs/ml-1m_enriched_times.csv` (configuration: CPU: AMD EPYC 7502P 32-Core Processor; RAM: 94GB; GPUs: ['NVIDIA A2']):

| Model | Execution Time (s) |
|---|---|
|TransE based model + cosine similarity;embedding_dim=150;scoring_fct_norm=1;entity_initializer=None;relation_initializer=None;relation_constrainer=None;regularizer=None;epochs=25;seed=42;triples=all|640.1 ± 10.02|
|TransH based model + cosine similarity;embedding_dim=150;scoring_fct_norm=2;entity_initializer=None;relation_initializer=None;relation_regularizer=None;epochs=25;seed=42;triples=all|996.2 ± 7.328|
|TransR based model + cosine similarity;embedding_dim=150;relation_dim=90;scoring_fct_norm=2;entity_initializer=None;entity_constrainer=None;relation_initializer=None;relation_constrainer=None;epochs=25;seed=42;triples=all|1148. ± 7.352|
|TransD based model + cosine similarity;embedding_dim=150;relation_dim=None;entity_initializer=None;entity_constrainer=None;relation_initializer=None;relation_constrainer=None;epochs=25;seed=42;triples=all|1458. ± 9.279|
|TuckER based model + cosine similarity;embedding_dim=200;relation_dim=None;dropout_0=0.3;dropout_1=0.4;dropout_2=0.5;apply_batch_normalization=True;relation_initializer=None;core_tensor_initializer=None;epochs=25;seed=42;triples=all|4667. ± 28.02|
|RESCAL based model + cosine similarity;embedding_dim=50;entity_initializer=None;relation_initializer=None;regularizer=None;epochs=25;seed=42;triples=all|657.3 ± 11.15|
|DistMult based model + cosine similarity;embedding_dim=50;entity_initializer=None;entity_constrainer=None;relation_initializer=None;regularizer=None;epochs=25;seed=42;triples=all|446.4 ± 9.818|
|ComplEx based model + cosine similarity;embedding_dim=100;entity_initializer=None;relation_initializer=None;regularizer=None;epochs=25;seed=42|749.6 ± 12.52|
|RotatE based model + cosine similarity;embedding_dim=200;entity_initializer=None;relation_initializer=None;relation_constrainer=None;regularizer=None;epochs=25;seed=42;triples=all|1124. ± 12.63|
|Node2Vec based model + cosine similarity;q=1.0;p=1.0;embedding_size=64|62.50 ± 3.393|
|Node2Vec based model + cosine similarity;q=0.6;p=0.8;embedding_size=64|65.73 ± 5.698|
|TransE based model + cosine similarity;embedding_dim=150;scoring_fct_norm=1;entity_initializer=None;relation_initializer=None;relation_constrainer=None;regularizer=None;epochs=25;seed=42;triples=ratings|428.7 ± 8.749|
|TransH based model + cosine similarity;embedding_dim=150;scoring_fct_norm=2;entity_initializer=None;relation_initializer=None;relation_regularizer=None;epochs=25;seed=42;triples=ratings|718.4 ± 7.618|
|TransD based model + cosine similarity;embedding_dim=150;relation_dim=None;entity_initializer=None;entity_constrainer=None;relation_initializer=None;relation_constrainer=None;epochs=25;seed=42;triples=ratings|855.1 ± 13.96|
|TuckER based model + cosine similarity;embedding_dim=200;relation_dim=None;dropout_0=0.3;dropout_1=0.4;dropout_2=0.5;apply_batch_normalization=True;relation_initializer=None;core_tensor_initializer=None;epochs=25;seed=42;triples=ratings|3907. ± 15.04|
|RESCAL based model + cosine similarity;embedding_dim=50;entity_initializer=None;relation_initializer=None;regularizer=None;epochs=25;seed=42;triples=ratings|594.5 ± 16.06|
|EPHEN based model + cosine similarity;embedding_model=sentence-transformers/all-mpnet-base-v2;embedding_model_kwargs=None;embed_with=abstract;iterations=30;mi=0.5.|592.6 ± 5.611|
|EPHEN based model + cosine similarity;embedding_model=deepwalk_based;embedding_model_kwargs={'config': {'save_weights': True}, 'parameters': {'walk_len': 10, 'p': 1.0, 'q': 1.0, 'n_walks': 50, 'embedding_size': 64, 'epochs': 1}};embed_with=graph;iterations=30;mi=0.5.|520.1 ± 4.842|

## lastfm

Experiment ran using the LastFM dataset with the following presented models and their configurations. The complete configuration can be found in `config_files/lastfm/run_lastfm.yml` and `config_files/gnns/run_gnns.yml`:

- Summarized results from `experiment_results/fixed_db16_runs/lastfm.csv`, `experiment_results/fixed_db16_runs/lastfm_gnns.csv`, `experiment_results/fixed_db16_runs/lastfm_newtrans.csv` and `experiment_results/gnns/lastfm.csv`:

| Model | MAP@10 | nDCG@10 |
|---|---|---|
|Node2Vec based model + cosine similarity;q=1.0;p=1.0;embedding_size=64|.0741 ± .0017|.1753 ± .0042|
|Node2Vec based model + cosine similarity;q=0.6;p=0.8;embedding_size=64|.0756 ± .0015|.1782 ± .0047|
|TransE based model + cosine similarity;embedding_dim=150;scoring_fct_norm=1;entity_initializer=None;relation_initializer=None;relation_constrainer=None;regularizer=None;epochs=25;seed=42;triples=ratings|.0001 ± .0000|.0002 ± .0001|
|TransH based model + cosine similarity;embedding_dim=150;scoring_fct_norm=2;entity_initializer=None;relation_initializer=None;relation_regularizer=None;epochs=25;seed=42;triples=ratings|.0002 ± .0001|.0005 ± .0001|
|TransR based model + cosine similarity;embedding_dim=150;relation_dim=90;scoring_fct_norm=2;entity_initializer=None;entity_constrainer=None;relation_initializer=None;relation_constrainer=None;epochs=25;seed=42;triples=all|.0001 ± .0000|.0002 ± .0001|
|TransD based model + cosine similarity;embedding_dim=150;relation_dim=None;entity_initializer=None;entity_constrainer=None;relation_initializer=None;relation_constrainer=None;epochs=25;seed=42;triples=ratings|.0002 ± .0000|.0005 ± .0002|
|TuckER based model + cosine similarity;embedding_dim=200;relation_dim=None;dropout_0=0.3;dropout_1=0.4;dropout_2=0.5;apply_batch_normalization=True;relation_initializer=None;core_tensor_initializer=None;epochs=25;seed=42;triples=ratings|.0002 ± .0001|.0004 ± .0001|
|RESCAL based model + cosine similarity;embedding_dim=50;entity_initializer=None;relation_initializer=None;regularizer=None;epochs=25;seed=42;triples=ratings|.0001 ± .0000|.0003 ± .0001|
|DistMult based model + cosine similarity;embedding_dim=50;entity_initializer=None;entity_constrainer=None;relation_initializer=None;regularizer=None;epochs=25;seed=42;triples=all|.0001 ± .0000|.0003 ± .0002|
|ComplEx based model + cosine similarity;embedding_dim=100;entity_initializer=None;relation_initializer=None;regularizer=None;epochs=25;seed=42|.0002 ± .0001|.0004 ± .0003|
|RotatE based model + cosine similarity;embedding_dim=200;entity_initializer=None;relation_initializer=None;relation_constrainer=None;regularizer=None;epochs=25;seed=42;triples=all|.0002 ± .0000|.0005 ± .0002|
|EPHEN based model + cosine similarity;embedding_model=sentence-transformers/all-mpnet-base-v2;embedding_model_kwargs=None;embed_with=name;iterations=30;mi=0.5.|.0002 ± .0001|.0006 ± .0003|
|EPHEN based model + cosine similarity;embedding_model=deepwalk_based;embedding_model_kwargs={'config': {'save_weights': True}, 'parameters': {'walk_len': 10, 'p': 1.0, 'q': 1.0, 'n_walks': 50, 'embedding_size': 64, 'epochs': 1}};embed_with=graph;iterations=30;mi=0.5.|.0757 ± .0025|.1775 ± .0047|
|BPRMF;embed_size=64;epoch=1000;regs[1e-05, 1e-05, 0.01]|.1032 ± .0013|.2362 ± .0036|
|CFKG;n_layers=3;adj_type=si;adj_uni_type=sum;alg_typebi|.0031 ± .0026|.0094 ± .0073|
|CKE;epoch=1000;kge_size=64;embed_size=64;regs=[1e-05, 1e-05, 0.01];lr=0.0001|.1049 ± .0033|.2380 ± .0085|
|KGAT;n_layers=3;adj_type=si;adj_uni_type=sum;alg_typebi|.1017 ± .0021|.2342 ± .0032|
|TransE based model + cosine similarity;embedding_dim=150;scoring_fct_norm=1;entity_initializer=None;relation_initializer=None;relation_constrainer=None;regularizer=None;epochs=25;seed=42;triples=all|.0001 ± .0000|.0003 ± .0002|
|TransH based model + cosine similarity;embedding_dim=150;scoring_fct_norm=2;entity_initializer=None;relation_initializer=None;relation_regularizer=None;epochs=25;seed=42;triples=all|.0002 ± .0000|.0003 ± .0001|
|TransD based model + cosine similarity;embedding_dim=150;relation_dim=None;entity_initializer=None;entity_constrainer=None;relation_initializer=None;relation_constrainer=None;epochs=25;seed=42;triples=all|.0002 ± .0000|.0005 ± .0002|
|TuckER based model + cosine similarity;embedding_dim=200;relation_dim=None;dropout_0=0.3;dropout_1=0.4;dropout_2=0.5;apply_batch_normalization=True;relation_initializer=None;core_tensor_initializer=None;epochs=25;seed=42;triples=all|.0002 ± .0001|.0006 ± .0003|
|RESCAL based model + cosine similarity;embedding_dim=50;entity_initializer=None;relation_initializer=None;regularizer=None;epochs=25;seed=42;triples=all|.0002 ± .0001|.0005 ± .0002|

- Summarized execution time results from `experiment_results/fixed_db16_runs/lastfm_gnns_times.csv` (configuration: CPU: Apple M3 Ultra; RAM: 256GB; GPUs: []):

| Model | Execution Time (s) |
|---|---|
|BPRMF;embed_size=64;epoch=1000;regs[1e-05, 1e-05, 0.01]|1883. ± 72.75|
|CFKG;n_layers=3;adj_type=si;adj_uni_type=sum;alg_typebi|7920. ± 67.19|
|CKE;epoch=1000;kge_size=64;embed_size=64;regs=[1e-05, 1e-05, 0.01];lr=0.0001|2536. ± 373.2|
|KGAT;n_layers=3;adj_type=si;adj_uni_type=sum;alg_typebi|19360. ± 1473.|

- Summarized execution time results from `experiment_results/fixed_db16_runs/lastfm_newtrans_times.csv` and `experiment_results/fixed_db16_runs/lastfm_times.csv` (configuration: CPU: AMD EPYC 7502P 32-Core Processor; RAM: 94GB; GPUs: ['NVIDIA A2']):

| Model | Execution Time (s) |
|---|---|
|TransE based model + cosine similarity;embedding_dim=150;scoring_fct_norm=1;entity_initializer=None;relation_initializer=None;relation_constrainer=None;regularizer=None;epochs=25;seed=42;triples=all|88.58 ± 14.20|
|TransH based model + cosine similarity;embedding_dim=150;scoring_fct_norm=2;entity_initializer=None;relation_initializer=None;relation_regularizer=None;epochs=25;seed=42;triples=all|136.9 ± 1.277|
|TransR based model + cosine similarity;embedding_dim=150;relation_dim=90;scoring_fct_norm=2;entity_initializer=None;entity_constrainer=None;relation_initializer=None;relation_constrainer=None;epochs=25;seed=42;triples=all|452.5 ± 1.159|
|TransD based model + cosine similarity;embedding_dim=150;relation_dim=None;entity_initializer=None;entity_constrainer=None;relation_initializer=None;relation_constrainer=None;epochs=25;seed=42;triples=all|184.4 ± 1.157|
|TuckER based model + cosine similarity;embedding_dim=200;relation_dim=None;dropout_0=0.3;dropout_1=0.4;dropout_2=0.5;apply_batch_normalization=True;relation_initializer=None;core_tensor_initializer=None;epochs=25;seed=42;triples=all|501.3 ± 2.368|
|RESCAL based model + cosine similarity;embedding_dim=50;entity_initializer=None;relation_initializer=None;regularizer=None;epochs=25;seed=42;triples=all|130.5 ± 1.846|
|DistMult based model + cosine similarity;embedding_dim=50;entity_initializer=None;entity_constrainer=None;relation_initializer=None;regularizer=None;epochs=25;seed=42;triples=all|52.82 ± 1.734|
|ComplEx based model + cosine similarity;embedding_dim=100;entity_initializer=None;relation_initializer=None;regularizer=None;epochs=25;seed=42|98.44 ± 2.447|
|RotatE based model + cosine similarity;embedding_dim=200;entity_initializer=None;relation_initializer=None;relation_constrainer=None;regularizer=None;epochs=25;seed=42;triples=all|154.5 ± 1.798|
|Node2Vec based model + cosine similarity;q=1.0;p=1.0;embedding_size=64|66.77 ± 1.416|
|Node2Vec based model + cosine similarity;q=0.6;p=0.8;embedding_size=64|64.84 ± 3.724|
|TransE based model + cosine similarity;embedding_dim=150;scoring_fct_norm=1;entity_initializer=None;relation_initializer=None;relation_constrainer=None;regularizer=None;epochs=25;seed=42;triples=ratings|56.40 ± .6367|
|TransH based model + cosine similarity;embedding_dim=150;scoring_fct_norm=2;entity_initializer=None;relation_initializer=None;relation_regularizer=None;epochs=25;seed=42;triples=ratings|87.21 ± 1.854|
|TransD based model + cosine similarity;embedding_dim=150;relation_dim=None;entity_initializer=None;entity_constrainer=None;relation_initializer=None;relation_constrainer=None;epochs=25;seed=42;triples=ratings|111.0 ± 1.613|
|TuckER based model + cosine similarity;embedding_dim=200;relation_dim=None;dropout_0=0.3;dropout_1=0.4;dropout_2=0.5;apply_batch_normalization=True;relation_initializer=None;core_tensor_initializer=None;epochs=25;seed=42;triples=ratings|381.7 ± 2.037|
|RESCAL based model + cosine similarity;embedding_dim=50;entity_initializer=None;relation_initializer=None;regularizer=None;epochs=25;seed=42;triples=ratings|104.8 ± 2.123|
|EPHEN based model + cosine similarity;embedding_model=sentence-transformers/all-mpnet-base-v2;embedding_model_kwargs=None;embed_with=name;iterations=30;mi=0.5.|262.9 ± .5831|
|EPHEN based model + cosine similarity;embedding_model=deepwalk_based;embedding_model_kwargs={'config': {'save_weights': True}, 'parameters': {'walk_len': 10, 'p': 1.0, 'q': 1.0, 'n_walks': 50, 'embedding_size': 64, 'epochs': 1}};embed_with=graph;iterations=30;mi=0.5.|144.7 ± 1.818|

## lastfm_enriched

Experiment ran using the LastFM dataset with DBpedia enrichment with the following presented models and their configurations. The complete configuration can be found in `config_files/lastfm/run_lastfm_enriched.yml` and `config_files/gnns/run_gnns.yml`:

- Summarized results from `experiment_results/fixed_db16_runs/lastfm_enriched.csv`, `experiment_results/fixed_db16_runs/lastfm_enriched_gnns.csv` and `experiment_results/fixed_db16_runs/lastfm_enriched_newtrans.csv`:

| Model | MAP@10 | nDCG@10 |
|---|---|---|
|Node2Vec based model + cosine similarity;q=1.0;p=1.0;embedding_size=64|.0840 ± .0021|.1988 ± .0036|
|Node2Vec based model + cosine similarity;q=0.6;p=0.8;embedding_size=64|.0839 ± .0021|.2000 ± .0040|
|TransE based model + cosine similarity;embedding_dim=150;scoring_fct_norm=1;entity_initializer=None;relation_initializer=None;relation_constrainer=None;regularizer=None;epochs=25;seed=42;triples=ratings|.0001 ± .0001|.0004 ± .0002|
|TransH based model + cosine similarity;embedding_dim=150;scoring_fct_norm=2;entity_initializer=None;relation_initializer=None;relation_regularizer=None;epochs=25;seed=42;triples=ratings|.0002 ± .0001|.0005 ± .0003|
|TransR based model + cosine similarity;embedding_dim=150;relation_dim=90;scoring_fct_norm=2;entity_initializer=None;entity_constrainer=None;relation_initializer=None;relation_constrainer=None;epochs=25;seed=42;triples=all|.0001 ± .0000|.0001 ± .0000|
|TransD based model + cosine similarity;embedding_dim=150;relation_dim=None;entity_initializer=None;entity_constrainer=None;relation_initializer=None;relation_constrainer=None;epochs=25;seed=42;triples=ratings|.0001 ± .0001|.0002 ± .0002|
|TuckER based model + cosine similarity;embedding_dim=200;relation_dim=None;dropout_0=0.3;dropout_1=0.4;dropout_2=0.5;apply_batch_normalization=True;relation_initializer=None;core_tensor_initializer=None;epochs=25;seed=42;triples=ratings|.0001 ± .0000|.0003 ± .0001|
|RESCAL based model + cosine similarity;embedding_dim=50;entity_initializer=None;relation_initializer=None;regularizer=None;epochs=25;seed=42;triples=ratings|.0002 ± .0000|.0004 ± .0001|
|DistMult based model + cosine similarity;embedding_dim=50;entity_initializer=None;entity_constrainer=None;relation_initializer=None;regularizer=None;epochs=25;seed=42;triples=all|.0002 ± .0001|.0005 ± .0002|
|ComplEx based model + cosine similarity;embedding_dim=100;entity_initializer=None;relation_initializer=None;regularizer=None;epochs=25;seed=42|.0002 ± .0000|.0004 ± .0001|
|RotatE based model + cosine similarity;embedding_dim=200;entity_initializer=None;relation_initializer=None;relation_constrainer=None;regularizer=None;epochs=25;seed=42;triples=all|.0002 ± .0000|.0004 ± .0002|
|EPHEN based model + cosine similarity;embedding_model=sentence-transformers/all-mpnet-base-v2;embedding_model_kwargs=None;embed_with=abstract;iterations=30;mi=0.5.|.0001 ± .0000|.0002 ± .0001|
|EPHEN based model + cosine similarity;embedding_model=deepwalk_based;embedding_model_kwargs={'config': {'save_weights': True}, 'parameters': {'walk_len': 10, 'p': 1.0, 'q': 1.0, 'n_walks': 50, 'embedding_size': 64, 'epochs': 1}};embed_with=graph;iterations=30;mi=0.5.|.0840 ± .0010|.1992 ± .0022|
|BPRMF;embed_size=64;epoch=1000;regs[1e-05, 1e-05, 0.01]|.1035 ± .0027|.2392 ± .0035|
|CFKG;n_layers=3;adj_type=si;adj_uni_type=sum;alg_typebi|.0015 ± .0011|.0045 ± .0030|
|CKE;epoch=1000;kge_size=64;embed_size=64;regs=[1e-05, 1e-05, 0.01];lr=0.0001|.1035 ± .0030|.2394 ± .0043|
|KGAT;n_layers=3;adj_type=si;adj_uni_type=sum;alg_typebi|.1005 ± .0043|.2327 ± .0099|
|TransE based model + cosine similarity;embedding_dim=150;scoring_fct_norm=1;entity_initializer=None;relation_initializer=None;relation_constrainer=None;regularizer=None;epochs=25;seed=42;triples=all|.0002 ± .0001|.0007 ± .0001|
|TransH based model + cosine similarity;embedding_dim=150;scoring_fct_norm=2;entity_initializer=None;relation_initializer=None;relation_regularizer=None;epochs=25;seed=42;triples=all|.0001 ± .0000|.0001 ± .0000|
|TransD based model + cosine similarity;embedding_dim=150;relation_dim=None;entity_initializer=None;entity_constrainer=None;relation_initializer=None;relation_constrainer=None;epochs=25;seed=42;triples=all|.0002 ± .0001|.0004 ± .0001|
|TuckER based model + cosine similarity;embedding_dim=200;relation_dim=None;dropout_0=0.3;dropout_1=0.4;dropout_2=0.5;apply_batch_normalization=True;relation_initializer=None;core_tensor_initializer=None;epochs=25;seed=42;triples=all|.0001 ± .0001|.0004 ± .0002|
|RESCAL based model + cosine similarity;embedding_dim=50;entity_initializer=None;relation_initializer=None;regularizer=None;epochs=25;seed=42;triples=all|.0002 ± .0000|.0005 ± .0002|

- Summarized execution time results from `experiment_results/fixed_db16_runs/lastfm_enriched_gnns_times.csv` (configuration: CPU: Apple M3 Ultra; RAM: 256GB; GPUs: []):

| Model | Execution Time (s) |
|---|---|
|BPRMF;embed_size=64;epoch=1000;regs[1e-05, 1e-05, 0.01]|6039. ± 103.1|
|CFKG;n_layers=3;adj_type=si;adj_uni_type=sum;alg_typebi|22980. ± 317.9|
|CKE;epoch=1000;kge_size=64;embed_size=64;regs=[1e-05, 1e-05, 0.01];lr=0.0001|8218. ± 92.23|
|KGAT;n_layers=3;adj_type=si;adj_uni_type=sum;alg_typebi|57490. ± 8615.|

- Summarized execution time results from `experiment_results/fixed_db16_runs/lastfm_enriched_newtrans_times.csv` and `experiment_results/fixed_db16_runs/lastfm_enriched_times.csv` (configuration: CPU: AMD EPYC 7502P 32-Core Processor; RAM: 94GB; GPUs: ['NVIDIA A2']):

| Model | Execution Time (s) |
|---|---|
|TransE based model + cosine similarity;embedding_dim=150;scoring_fct_norm=1;entity_initializer=None;relation_initializer=None;relation_constrainer=None;regularizer=None;epochs=25;seed=42;triples=all|302.9 ± 18.85|
|TransH based model + cosine similarity;embedding_dim=150;scoring_fct_norm=2;entity_initializer=None;relation_initializer=None;relation_regularizer=None;epochs=25;seed=42;triples=all|514.0 ± 2.534|
|TransR based model + cosine similarity;embedding_dim=150;relation_dim=90;scoring_fct_norm=2;entity_initializer=None;entity_constrainer=None;relation_initializer=None;relation_constrainer=None;epochs=25;seed=42;triples=all|1295. ± 5.548|
|TransD based model + cosine similarity;embedding_dim=150;relation_dim=None;entity_initializer=None;entity_constrainer=None;relation_initializer=None;relation_constrainer=None;epochs=25;seed=42;triples=all|716.4 ± 4.227|
|TuckER based model + cosine similarity;embedding_dim=200;relation_dim=None;dropout_0=0.3;dropout_1=0.4;dropout_2=0.5;apply_batch_normalization=True;relation_initializer=None;core_tensor_initializer=None;epochs=25;seed=42;triples=all|1444. ± 4.735|
|RESCAL based model + cosine similarity;embedding_dim=50;entity_initializer=None;relation_initializer=None;regularizer=None;epochs=25;seed=42;triples=all|353.9 ± 3.037|
|DistMult based model + cosine similarity;embedding_dim=50;entity_initializer=None;entity_constrainer=None;relation_initializer=None;regularizer=None;epochs=25;seed=42;triples=all|152.1 ± 2.374|
|ComplEx based model + cosine similarity;embedding_dim=100;entity_initializer=None;relation_initializer=None;regularizer=None;epochs=25;seed=42|362.6 ± 4.248|
|RotatE based model + cosine similarity;embedding_dim=200;entity_initializer=None;relation_initializer=None;relation_constrainer=None;regularizer=None;epochs=25;seed=42;triples=all|643.6 ± 4.670|
|Node2Vec based model + cosine similarity;q=1.0;p=1.0;embedding_size=64|171.7 ± 4.597|
|Node2Vec based model + cosine similarity;q=0.6;p=0.8;embedding_size=64|169.2 ± 2.115|
|TransE based model + cosine similarity;embedding_dim=150;scoring_fct_norm=1;entity_initializer=None;relation_initializer=None;relation_constrainer=None;regularizer=None;epochs=25;seed=42;triples=ratings|69.51 ± 3.929|
|TransH based model + cosine similarity;embedding_dim=150;scoring_fct_norm=2;entity_initializer=None;relation_initializer=None;relation_regularizer=None;epochs=25;seed=42;triples=ratings|97.41 ± 3.335|
|TransD based model + cosine similarity;embedding_dim=150;relation_dim=None;entity_initializer=None;entity_constrainer=None;relation_initializer=None;relation_constrainer=None;epochs=25;seed=42;triples=ratings|122.5 ± 2.912|
|TuckER based model + cosine similarity;embedding_dim=200;relation_dim=None;dropout_0=0.3;dropout_1=0.4;dropout_2=0.5;apply_batch_normalization=True;relation_initializer=None;core_tensor_initializer=None;epochs=25;seed=42;triples=ratings|392.8 ± 3.085|
|RESCAL based model + cosine similarity;embedding_dim=50;entity_initializer=None;relation_initializer=None;regularizer=None;epochs=25;seed=42;triples=ratings|116.9 ± 4.735|
|EPHEN based model + cosine similarity;embedding_model=sentence-transformers/all-mpnet-base-v2;embedding_model_kwargs=None;embed_with=abstract;iterations=30;mi=0.5.|450.5 ± 1.035|
|EPHEN based model + cosine similarity;embedding_model=deepwalk_based;embedding_model_kwargs={'config': {'save_weights': True}, 'parameters': {'walk_len': 10, 'p': 1.0, 'q': 1.0, 'n_walks': 50, 'embedding_size': 64, 'epochs': 1}};embed_with=graph;iterations=30;mi=0.5.|368.2 ± 6.358|

## douban-movie

Experiment ran using the Douban Movie dataset with the following presented models and their configurations. The complete configuration can be found in `config_files/douban/run_douban-movie.yml` and `config_files/douban/run_gnns_douban-movie.yml`:

- Summarized results from `experiment_results/fixed_db16_runs/douban-movie.csv`, `experiment_results/fixed_db16_runs/douban-movie_e2rec.csv`, `experiment_results/fixed_db16_runs/douban-movie_gnns.csv` and `experiment_results/fixed_db16_runs/douban-movie_newtrans.csv`:

| Model | MAP@10 | nDCG@10 |
|---|---|---|
|Node2Vec based model + cosine similarity;q=1.0;p=1.0;embedding_size=64|.7416 ± .0080|.8109 ± .0065|
|Node2Vec based model + cosine similarity;q=0.6;p=0.8;embedding_size=64|.7418 ± .0069|.8112 ± .0060|
|TransE based model + cosine similarity;embedding_dim=150;scoring_fct_norm=1;entity_initializer=None;relation_initializer=None;relation_constrainer=None;regularizer=None;epochs=25;seed=42;triples=ratings|.5839 ± .0049|.6737 ± .0032|
|TransH based model + cosine similarity;embedding_dim=150;scoring_fct_norm=2;entity_initializer=None;relation_initializer=None;relation_regularizer=None;epochs=25;seed=42;triples=ratings|.5773 ± .0030|.6664 ± .0016|
|TransR based model + cosine similarity;embedding_dim=150;relation_dim=90;scoring_fct_norm=2;entity_initializer=None;entity_constrainer=None;relation_initializer=None;relation_constrainer=None;epochs=25;seed=42;triples=all|.5900 ± .0041|.6784 ± .0021|
|TransD based model + cosine similarity;embedding_dim=150;relation_dim=None;entity_initializer=None;entity_constrainer=None;relation_initializer=None;relation_constrainer=None;epochs=25;seed=42;triples=ratings|.5909 ± .0038|.6798 ± .0022|
|TuckER based model + cosine similarity;embedding_dim=200;relation_dim=None;dropout_0=0.3;dropout_1=0.4;dropout_2=0.5;apply_batch_normalization=True;relation_initializer=None;core_tensor_initializer=None;epochs=25;seed=42;triples=ratings|.5927 ± .0052|.6800 ± .0027|
|RESCAL based model + cosine similarity;embedding_dim=50;entity_initializer=None;relation_initializer=None;regularizer=None;epochs=25;seed=42;triples=ratings|.5929 ± .0058|.6809 ± .0035|
|DistMult based model + cosine similarity;embedding_dim=50;entity_initializer=None;entity_constrainer=None;relation_initializer=None;regularizer=None;epochs=25;seed=42;triples=all|.5915 ± .0033|.6781 ± .0014|
|ComplEx based model + cosine similarity;embedding_dim=100;entity_initializer=None;relation_initializer=None;regularizer=None;epochs=25;seed=42|.5877 ± .0028|.6776 ± .0022|
|RotatE based model + cosine similarity;embedding_dim=200;entity_initializer=None;relation_initializer=None;relation_constrainer=None;regularizer=None;epochs=25;seed=42;triples=all|.5911 ± .0036|.6792 ± .0022|
|EPHEN based model + cosine similarity;embedding_model=sentence-transformers/all-mpnet-base-v2;embedding_model_kwargs=None;embed_with=name_EN;iterations=30;mi=0.5.|.5925 ± .0035|.6586 ± .0018|
|EPHEN based model + cosine similarity;embedding_model=deepwalk_based;embedding_model_kwargs={'config': {'save_weights': True}, 'parameters': {'walk_len': 10, 'p': 1.0, 'q': 1.0, 'n_walks': 50, 'embedding_size': 64, 'epochs': 1}};embed_with=graph;iterations=30;mi=0.5.|.7401 ± .0046|.8086 ± .0042|
|Entity2Rec;embedding_model=deepwalk_based;embedding_model_kwargs={'config': {'save_weights': True}, 'parameters': {'walk_len': 10, 'p': 1.0, 'q': 1.0, 'n_walks': 50, 'embedding_size': 64, 'epochs': 1}};run_all=False;workers=16;iterations=1;collab_only=False;content_only=False|.5956 ± .0134|.6846 ± .0089|
|BPRMF;embed_size=64;epoch=1000;regs[1e-05, 1e-05, 0.01]|.3091 ± .0036|.3452 ± .0029|
|CFKG;n_layers=3;adj_type=si;adj_uni_type=sum;alg_typebi|.3031 ± .0048|.3398 ± .0036|
|TransE based model + cosine similarity;embedding_dim=150;scoring_fct_norm=1;entity_initializer=None;relation_initializer=None;relation_constrainer=None;regularizer=None;epochs=25;seed=42;triples=all|.5908 ± .0047|.6787 ± .0025|
|TransH based model + cosine similarity;embedding_dim=150;scoring_fct_norm=2;entity_initializer=None;relation_initializer=None;relation_regularizer=None;epochs=25;seed=42;triples=all|.5581 ± .0043|.6476 ± .0024|
|TransD based model + cosine similarity;embedding_dim=150;relation_dim=None;entity_initializer=None;entity_constrainer=None;relation_initializer=None;relation_constrainer=None;epochs=25;seed=42;triples=all|.5905 ± .0034|.6792 ± .0016|
|TuckER based model + cosine similarity;embedding_dim=200;relation_dim=None;dropout_0=0.3;dropout_1=0.4;dropout_2=0.5;apply_batch_normalization=True;relation_initializer=None;core_tensor_initializer=None;epochs=25;seed=42;triples=all|.5921 ± .0033|.6796 ± .0024|
|RESCAL based model + cosine similarity;embedding_dim=50;entity_initializer=None;relation_initializer=None;regularizer=None;epochs=25;seed=42;triples=all|.5904 ± .0037|.6792 ± .0016|

- Summarized execution time results from `experiment_results/fixed_db16_runs/douban-movie_e2rec_times.csv`, `experiment_results/fixed_db16_runs/douban-movie_gnns_times.csv`, `experiment_results/fixed_db16_runs/douban-movie_newtrans_times.csv` and `experiment_results/fixed_db16_runs/douban-movie_times.csv` (configuration: CPU: AMD EPYC 7502P 32-Core Processor; RAM: 94GB; GPUs: ['NVIDIA A2']):

| Model | Execution Time (s) |
|---|---|
|Entity2Rec;embedding_model=deepwalk_based;embedding_model_kwargs={'config': {'save_weights': True}, 'parameters': {'walk_len': 10, 'p': 1.0, 'q': 1.0, 'n_walks': 50, 'embedding_size': 64, 'epochs': 1}};run_all=False;workers=16;iterations=1;collab_only=False;content_only=False|6644. ± 121.4|
|BPRMF;embed_size=64;epoch=1000;regs[1e-05, 1e-05, 0.01]|3369. ± 697.7|
|CFKG;n_layers=3;adj_type=si;adj_uni_type=sum;alg_typebi|25620. ± 2786.|
|TransE based model + cosine similarity;embedding_dim=150;scoring_fct_norm=1;entity_initializer=None;relation_initializer=None;relation_constrainer=None;regularizer=None;epochs=25;seed=42;triples=all|168.8 ± 62.17|
|TransH based model + cosine similarity;embedding_dim=150;scoring_fct_norm=2;entity_initializer=None;relation_initializer=None;relation_regularizer=None;epochs=25;seed=42;triples=all|161.7 ± 3.621|
|TransR based model + cosine similarity;embedding_dim=150;relation_dim=90;scoring_fct_norm=2;entity_initializer=None;entity_constrainer=None;relation_initializer=None;relation_constrainer=None;epochs=25;seed=42;triples=all|166.4 ± 2.824|
|TransD based model + cosine similarity;embedding_dim=150;relation_dim=None;entity_initializer=None;entity_constrainer=None;relation_initializer=None;relation_constrainer=None;epochs=25;seed=42;triples=all|171.2 ± 3.577|
|TuckER based model + cosine similarity;embedding_dim=200;relation_dim=None;dropout_0=0.3;dropout_1=0.4;dropout_2=0.5;apply_batch_normalization=True;relation_initializer=None;core_tensor_initializer=None;epochs=25;seed=42;triples=all|453.5 ± 7.599|
|RESCAL based model + cosine similarity;embedding_dim=50;entity_initializer=None;relation_initializer=None;regularizer=None;epochs=25;seed=42;triples=all|148.1 ± 5.182|
|DistMult based model + cosine similarity;embedding_dim=50;entity_initializer=None;entity_constrainer=None;relation_initializer=None;regularizer=None;epochs=25;seed=42;triples=all|129.5 ± 3.520|
|ComplEx based model + cosine similarity;embedding_dim=100;entity_initializer=None;relation_initializer=None;regularizer=None;epochs=25;seed=42|136.9 ± 3.762|
|RotatE based model + cosine similarity;embedding_dim=200;entity_initializer=None;relation_initializer=None;relation_constrainer=None;regularizer=None;epochs=25;seed=42;triples=all|143.6 ± 3.909|
|Node2Vec based model + cosine similarity;q=1.0;p=1.0;embedding_size=64|834.3 ± 24.82|
|Node2Vec based model + cosine similarity;q=0.6;p=0.8;embedding_size=64|823.1 ± 29.22|
|TransE based model + cosine similarity;embedding_dim=150;scoring_fct_norm=1;entity_initializer=None;relation_initializer=None;relation_constrainer=None;regularizer=None;epochs=25;seed=42;triples=ratings|110.7 ± 1.628|
|TransH based model + cosine similarity;embedding_dim=150;scoring_fct_norm=2;entity_initializer=None;relation_initializer=None;relation_regularizer=None;epochs=25;seed=42;triples=ratings|126.1 ± 3.252|
|TransD based model + cosine similarity;embedding_dim=150;relation_dim=None;entity_initializer=None;entity_constrainer=None;relation_initializer=None;relation_constrainer=None;epochs=25;seed=42;triples=ratings|134.4 ± 5.008|
|TuckER based model + cosine similarity;embedding_dim=200;relation_dim=None;dropout_0=0.3;dropout_1=0.4;dropout_2=0.5;apply_batch_normalization=True;relation_initializer=None;core_tensor_initializer=None;epochs=25;seed=42;triples=ratings|404.2 ± 8.478|
|RESCAL based model + cosine similarity;embedding_dim=50;entity_initializer=None;relation_initializer=None;regularizer=None;epochs=25;seed=42;triples=ratings|117.1 ± 4.573|
|EPHEN based model + cosine similarity;embedding_model=sentence-transformers/all-mpnet-base-v2;embedding_model_kwargs=None;embed_with=name_EN;iterations=30;mi=0.5.|1099. ± 2.803|
|EPHEN based model + cosine similarity;embedding_model=deepwalk_based;embedding_model_kwargs={'config': {'save_weights': True}, 'parameters': {'walk_len': 10, 'p': 1.0, 'q': 1.0, 'n_walks': 50, 'embedding_size': 64, 'epochs': 1}};embed_with=graph;iterations=30;mi=0.5.|1488. ± 13.74|

## douban-movie_enriched

Experiment ran using the Douban Movie dataset with DBpedia enrichment with the following presented models and their configurations. The complete configuration can be found in `config_files/douban/run_douban-movie_enriched.yml` and `config_files/gnns/run_gnns.yml`:

- Summarized results from `experiment_results/fixed_db16_runs/douban-movie_enriched.csv`, `experiment_results/fixed_db16_runs/douban-movie_enriched_e2rec.csv`, `experiment_results/fixed_db16_runs/douban-movie_enriched_gnns.csv` and `experiment_results/fixed_db16_runs/douban-movie_enriched_newtrans.csv`:

| Model | MAP@10 | nDCG@10 |
|---|---|---|
|Node2Vec based model + cosine similarity;q=1.0;p=1.0;embedding_size=64|.7371 ± .0064|.8043 ± .0060|
|Node2Vec based model + cosine similarity;q=0.6;p=0.8;embedding_size=64|.7367 ± .0050|.8039 ± .0048|
|TransE based model + cosine similarity;embedding_dim=150;scoring_fct_norm=1;entity_initializer=None;relation_initializer=None;relation_constrainer=None;regularizer=None;epochs=25;seed=42;triples=ratings|.5838 ± .0046|.6738 ± .0038|
|TransH based model + cosine similarity;embedding_dim=150;scoring_fct_norm=2;entity_initializer=None;relation_initializer=None;relation_regularizer=None;epochs=25;seed=42;triples=ratings|.5777 ± .0029|.6669 ± .0025|
|TransR based model + cosine similarity;embedding_dim=150;relation_dim=90;scoring_fct_norm=2;entity_initializer=None;entity_constrainer=None;relation_initializer=None;relation_constrainer=None;epochs=25;seed=42;triples=all|.5891 ± .0041|.6780 ± .0022|
|TransD based model + cosine similarity;embedding_dim=150;relation_dim=None;entity_initializer=None;entity_constrainer=None;relation_initializer=None;relation_constrainer=None;epochs=25;seed=42;triples=ratings|.5913 ± .0032|.6799 ± .0015|
|TuckER based model + cosine similarity;embedding_dim=200;relation_dim=None;dropout_0=0.3;dropout_1=0.4;dropout_2=0.5;apply_batch_normalization=True;relation_initializer=None;core_tensor_initializer=None;epochs=25;seed=42;triples=ratings|.5930 ± .0036|.6808 ± .0015|
|RESCAL based model + cosine similarity;embedding_dim=50;entity_initializer=None;relation_initializer=None;regularizer=None;epochs=25;seed=42;triples=ratings|.5935 ± .0049|.6819 ± .0030|
|DistMult based model + cosine similarity;embedding_dim=50;entity_initializer=None;entity_constrainer=None;relation_initializer=None;regularizer=None;epochs=25;seed=42;triples=all|.5917 ± .0049|.6783 ± .0019|
|ComplEx based model + cosine similarity;embedding_dim=100;entity_initializer=None;relation_initializer=None;regularizer=None;epochs=25;seed=42|.5875 ± .0042|.6774 ± .0020|
|RotatE based model + cosine similarity;embedding_dim=200;entity_initializer=None;relation_initializer=None;relation_constrainer=None;regularizer=None;epochs=25;seed=42;triples=all|.5912 ± .0044|.6796 ± .0020|
|EPHEN based model + cosine similarity;embedding_model=sentence-transformers/all-mpnet-base-v2;embedding_model_kwargs=None;embed_with=abstract;iterations=30;mi=0.5.|.5283 ± .0032|.6225 ± .0019|
|EPHEN based model + cosine similarity;embedding_model=deepwalk_based;embedding_model_kwargs={'config': {'save_weights': True}, 'parameters': {'walk_len': 10, 'p': 1.0, 'q': 1.0, 'n_walks': 50, 'embedding_size': 64, 'epochs': 1}};embed_with=graph;iterations=30;mi=0.5.|.7372 ± .0044|.8044 ± .0047|
|Entity2Rec;embedding_model=deepwalk_based;embedding_model_kwargs={'config': {'save_weights': True}, 'parameters': {'walk_len': 10, 'p': 1.0, 'q': 1.0, 'n_walks': 50, 'embedding_size': 64, 'epochs': 1}};run_all=False;workers=16;iterations=1;collab_only=False;content_only=False|.5944 ± .0089|.6829 ± .0081|
|BPRMF;embed_size=64;epoch=1000;regs[1e-05, 1e-05, 0.01]|.3136 ± .0035|.3544 ± .0020|
|CFKG;n_layers=3;adj_type=si;adj_uni_type=sum;alg_typebi|.3096 ± .0020|.3509 ± .0012|
|CKE;epoch=1000;kge_size=64;embed_size=64;regs=[1e-05, 1e-05, 0.01];lr=0.0001|.3135 ± .0036|.3543 ± .0021|
|KGAT;n_layers=3;adj_type=si;adj_uni_type=sum;alg_typebi|.3116 ± .0025|.3527 ± .0015|
|TransE based model + cosine similarity;embedding_dim=150;scoring_fct_norm=1;entity_initializer=None;relation_initializer=None;relation_constrainer=None;regularizer=None;epochs=25;seed=42;triples=all|.5895 ± .0024|.6774 ± .0014|
|TransH based model + cosine similarity;embedding_dim=150;scoring_fct_norm=2;entity_initializer=None;relation_initializer=None;relation_regularizer=None;epochs=25;seed=42;triples=all|.5744 ± .0025|.6623 ± .0014|
|TransD based model + cosine similarity;embedding_dim=150;relation_dim=None;entity_initializer=None;entity_constrainer=None;relation_initializer=None;relation_constrainer=None;epochs=25;seed=42;triples=all|.5884 ± .0025|.6778 ± .0027|
|TuckER based model + cosine similarity;embedding_dim=200;relation_dim=None;dropout_0=0.3;dropout_1=0.4;dropout_2=0.5;apply_batch_normalization=True;relation_initializer=None;core_tensor_initializer=None;epochs=25;seed=42;triples=all|.5913 ± .0039|.6797 ± .0019|
|RESCAL based model + cosine similarity;embedding_dim=50;entity_initializer=None;relation_initializer=None;regularizer=None;epochs=25;seed=42;triples=all|.5946 ± .0042|.6826 ± .0023|

- Summarized execution time results from `experiment_results/fixed_db16_runs/douban-movie_enriched_e2rec_times.csv`, `experiment_results/fixed_db16_runs/douban-movie_enriched_gnns_times.csv`, `experiment_results/fixed_db16_runs/douban-movie_enriched_newtrans_times.csv` and `experiment_results/fixed_db16_runs/douban-movie_enriched_times.csv` (configuration: CPU: AMD EPYC 7502P 32-Core Processor; RAM: 94GB; GPUs: ['NVIDIA A2']):

| Model | Execution Time (s) |
|---|---|
|Entity2Rec;embedding_model=deepwalk_based;embedding_model_kwargs={'config': {'save_weights': True}, 'parameters': {'walk_len': 10, 'p': 1.0, 'q': 1.0, 'n_walks': 50, 'embedding_size': 64, 'epochs': 1}};run_all=False;workers=16;iterations=1;collab_only=False;content_only=False|6532. ± 107.9|
|BPRMF;embed_size=64;epoch=1000;regs[1e-05, 1e-05, 0.01]|3609. ± 736.6|
|CFKG;n_layers=3;adj_type=si;adj_uni_type=sum;alg_typebi|30840. ± 3791.|
|CKE;epoch=1000;kge_size=64;embed_size=64;regs=[1e-05, 1e-05, 0.01];lr=0.0001|4083. ± 119.5|
|KGAT;n_layers=3;adj_type=si;adj_uni_type=sum;alg_typebi|45950. ± 7669.|
|TransE based model + cosine similarity;embedding_dim=150;scoring_fct_norm=1;entity_initializer=None;relation_initializer=None;relation_constrainer=None;regularizer=None;epochs=25;seed=42;triples=all|133.2 ± 24.75|
|TransH based model + cosine similarity;embedding_dim=150;scoring_fct_norm=2;entity_initializer=None;relation_initializer=None;relation_regularizer=None;epochs=25;seed=42;triples=all|147.7 ± 6.825|
|TransR based model + cosine similarity;embedding_dim=150;relation_dim=90;scoring_fct_norm=2;entity_initializer=None;entity_constrainer=None;relation_initializer=None;relation_constrainer=None;epochs=25;seed=42;triples=all|154.3 ± 7.779|
|TransD based model + cosine similarity;embedding_dim=150;relation_dim=None;entity_initializer=None;entity_constrainer=None;relation_initializer=None;relation_constrainer=None;epochs=25;seed=42;triples=all|156.8 ± 2.038|
|TuckER based model + cosine similarity;embedding_dim=200;relation_dim=None;dropout_0=0.3;dropout_1=0.4;dropout_2=0.5;apply_batch_normalization=True;relation_initializer=None;core_tensor_initializer=None;epochs=25;seed=42;triples=all|439.0 ± 9.045|
|RESCAL based model + cosine similarity;embedding_dim=50;entity_initializer=None;relation_initializer=None;regularizer=None;epochs=25;seed=42;triples=all|131.8 ± 2.609|
|DistMult based model + cosine similarity;embedding_dim=50;entity_initializer=None;entity_constrainer=None;relation_initializer=None;regularizer=None;epochs=25;seed=42;triples=all|112.7 ± 2.430|
|ComplEx based model + cosine similarity;embedding_dim=100;entity_initializer=None;relation_initializer=None;regularizer=None;epochs=25;seed=42|119.0 ± 2.929|
|RotatE based model + cosine similarity;embedding_dim=200;entity_initializer=None;relation_initializer=None;relation_constrainer=None;regularizer=None;epochs=25;seed=42;triples=all|127.1 ± 3.799|
|Node2Vec based model + cosine similarity;q=1.0;p=1.0;embedding_size=64|832.9 ± 15.72|
|Node2Vec based model + cosine similarity;q=0.6;p=0.8;embedding_size=64|856.7 ± 12.74|
|TransE based model + cosine similarity;embedding_dim=150;scoring_fct_norm=1;entity_initializer=None;relation_initializer=None;relation_constrainer=None;regularizer=None;epochs=25;seed=42;triples=ratings|112.4 ± 4.230|
|TransH based model + cosine similarity;embedding_dim=150;scoring_fct_norm=2;entity_initializer=None;relation_initializer=None;relation_regularizer=None;epochs=25;seed=42;triples=ratings|129.6 ± 5.001|
|TransD based model + cosine similarity;embedding_dim=150;relation_dim=None;entity_initializer=None;entity_constrainer=None;relation_initializer=None;relation_constrainer=None;epochs=25;seed=42;triples=ratings|138.6 ± 5.678|
|TuckER based model + cosine similarity;embedding_dim=200;relation_dim=None;dropout_0=0.3;dropout_1=0.4;dropout_2=0.5;apply_batch_normalization=True;relation_initializer=None;core_tensor_initializer=None;epochs=25;seed=42;triples=ratings|406.2 ± 9.683|
|RESCAL based model + cosine similarity;embedding_dim=50;entity_initializer=None;relation_initializer=None;regularizer=None;epochs=25;seed=42;triples=ratings|120.4 ± 5.355|
|EPHEN based model + cosine similarity;embedding_model=sentence-transformers/all-mpnet-base-v2;embedding_model_kwargs=None;embed_with=abstract;iterations=30;mi=0.5.|1114. ± 7.497|
|EPHEN based model + cosine similarity;embedding_model=deepwalk_based;embedding_model_kwargs={'config': {'save_weights': True}, 'parameters': {'walk_len': 10, 'p': 1.0, 'q': 1.0, 'n_walks': 50, 'embedding_size': 64, 'epochs': 1}};embed_with=graph;iterations=30;mi=0.5.|1470. ± 16.06|

## mind-small

Experiment ran using the MIND-small dataset with the following presented models and their configurations. The complete configuration can be found in `config_files/mind-small/run_mind-small.yml` and `config_files/mind-small/run_mind-small_gnns.yml`:

- Summarized results from `experiment_results/mind/mind-small_bPRMF.csv`, `experiment_results/mind/mind-small_cKE.csv`, `experiment_results/mind/mind-small_deep.csv` and `experiment_results/mind/mind-small_trans.csv`:

| Model | MAP@10 | nDCG@10 |
|---|---|---|
|BPRMF;embed_size=64;epoch=1000;regs[1e-05, 1e-05, 0.01]|.0000 ± .0000|.0000 ± .0000|
|CKE;epoch=1000;kge_size=64;embed_size=64;regs=[1e-05, 1e-05, 0.01];lr=0.0001|.0000 ± .0000|.0000 ± .0000|
|Node2Vec based model + cosine similarity;q=1.0;p=1.0;embedding_size=64|.1690 ± .0016|.0316 ± .0008|
|Node2Vec based model + cosine similarity;q=0.6;p=0.8;embedding_size=64|.1694 ± .0024|.0318 ± .0007|
|EPHEN based model + cosine similarity;embedding_model=sentence-transformers/all-mpnet-base-v2;embedding_model_kwargs=None;embed_with=abstract;iterations=30;mi=0.5.|.0000 ± .0000|.0000 ± .0000|
|EPHEN based model + cosine similarity;embedding_model=deepwalk_based;embedding_model_kwargs={'config': {'save_weights': True}, 'parameters': {'walk_len': 10, 'p': 1.0, 'q': 1.0, 'n_walks': 50, 'embedding_size': 64, 'epochs': 1}};embed_with=graph;iterations=30;mi=0.5.|.1688 ± .0030|.0317 ± .0009|
|TransE based model + cosine similarity;embedding_dim=150;scoring_fct_norm=1;entity_initializer=None;relation_initializer=None;relation_constrainer=None;regularizer=None;epochs=25;seed=42;triples=all|.0000 ± .0000|.0000 ± .0000|
|TransH based model + cosine similarity;embedding_dim=150;scoring_fct_norm=2;entity_initializer=None;relation_initializer=None;relation_regularizer=None;epochs=25;seed=42;triples=all|.0000 ± .0000|.0000 ± .0000|
|TransR based model + cosine similarity;embedding_dim=150;relation_dim=90;scoring_fct_norm=2;entity_initializer=None;entity_constrainer=None;relation_initializer=None;relation_constrainer=None;epochs=25;seed=42;triples=all|.0000 ± .0000|.0000 ± .0000|
|TransD based model + cosine similarity;embedding_dim=150;relation_dim=None;entity_initializer=None;entity_constrainer=None;relation_initializer=None;relation_constrainer=None;epochs=25;seed=42;triples=all|.0000 ± .0000|.0000 ± .0000|
|TuckER based model + cosine similarity;embedding_dim=200;relation_dim=None;dropout_0=0.3;dropout_1=0.4;dropout_2=0.5;apply_batch_normalization=True;relation_initializer=None;core_tensor_initializer=None;epochs=25;seed=42;triples=all|.0061 ± .0022|.0026 ± .0011|
|RESCAL based model + cosine similarity;embedding_dim=50;entity_initializer=None;relation_initializer=None;regularizer=None;epochs=25;seed=42;triples=all|.0009 ± .0001|.0002 ± .0000|
|DistMult based model + cosine similarity;embedding_dim=50;entity_initializer=None;entity_constrainer=None;relation_initializer=None;regularizer=None;epochs=25;seed=42;triples=all|.0000 ± .0000|.0000 ± .0000|
|ComplEx based model + cosine similarity;embedding_dim=100;entity_initializer=None;relation_initializer=None;regularizer=None;epochs=25;seed=42|.0001 ± .0000|.0000 ± .0000|
|RotatE based model + cosine similarity;embedding_dim=200;entity_initializer=None;relation_initializer=None;relation_constrainer=None;regularizer=None;epochs=25;seed=42;triples=all|.0001 ± .0000|.0000 ± .0000|

- Summarized execution time results from `experiment_results/mind/mind-small_bPRMF_times.csv` and `experiment_results/mind/mind-small_cKE_times.csv` (configuration: CPU: Apple M3 Ultra; RAM: 256GB; GPUs: []):

| Model | Execution Time (s) |
|---|---|
|BPRMF;embed_size=64;epoch=1000;regs[1e-05, 1e-05, 0.01]|86580. ± 1490.|
|CKE;epoch=1000;kge_size=64;embed_size=64;regs=[1e-05, 1e-05, 0.01];lr=0.0001|146500. ± 2456.|

- Summarized execution time results from `experiment_results/mind/mind-small_deep_times.csv` and `experiment_results/mind/mind-small_trans_times.csv` (configuration: CPU: AMD EPYC 7502P 32-Core Processor; RAM: 94GB; GPUs: ['NVIDIA A2']):

| Model | Execution Time (s) |
|---|---|
|Node2Vec based model + cosine similarity;q=1.0;p=1.0;embedding_size=64|630.6 ± 18.38|
|Node2Vec based model + cosine similarity;q=0.6;p=0.8;embedding_size=64|588.5 ± 14.66|
|EPHEN based model + cosine similarity;embedding_model=sentence-transformers/all-mpnet-base-v2;embedding_model_kwargs=None;embed_with=abstract;iterations=30;mi=0.5.|3560. ± 55.53|
|EPHEN based model + cosine similarity;embedding_model=deepwalk_based;embedding_model_kwargs={'config': {'save_weights': True}, 'parameters': {'walk_len': 10, 'p': 1.0, 'q': 1.0, 'n_walks': 50, 'embedding_size': 64, 'epochs': 1}};embed_with=graph;iterations=30;mi=0.5.|3143. ± 47.80|
|TransE based model + cosine similarity;embedding_dim=150;scoring_fct_norm=1;entity_initializer=None;relation_initializer=None;relation_constrainer=None;regularizer=None;epochs=25;seed=42;triples=all|14020. ± 81.00|
|TransH based model + cosine similarity;embedding_dim=150;scoring_fct_norm=2;entity_initializer=None;relation_initializer=None;relation_regularizer=None;epochs=25;seed=42;triples=all|23460. ± 91.77|
|TransR based model + cosine similarity;embedding_dim=150;relation_dim=90;scoring_fct_norm=2;entity_initializer=None;entity_constrainer=None;relation_initializer=None;relation_constrainer=None;epochs=25;seed=42;triples=all|21360. ± 91.80|
|TransD based model + cosine similarity;embedding_dim=150;relation_dim=None;entity_initializer=None;entity_constrainer=None;relation_initializer=None;relation_constrainer=None;epochs=25;seed=42;triples=all|34840. ± 104.9|
|TuckER based model + cosine similarity;embedding_dim=200;relation_dim=None;dropout_0=0.3;dropout_1=0.4;dropout_2=0.5;apply_batch_normalization=True;relation_initializer=None;core_tensor_initializer=None;epochs=25;seed=42;triples=all|28660. ± 109.3|
|RESCAL based model + cosine similarity;embedding_dim=50;entity_initializer=None;relation_initializer=None;regularizer=None;epochs=25;seed=42;triples=all|7069. ± 66.52|
|DistMult based model + cosine similarity;embedding_dim=50;entity_initializer=None;entity_constrainer=None;relation_initializer=None;regularizer=None;epochs=25;seed=42;triples=all|6113. ± 48.91|
|ComplEx based model + cosine similarity;embedding_dim=100;entity_initializer=None;relation_initializer=None;regularizer=None;epochs=25;seed=42|17130. ± 77.65|
|RotatE based model + cosine similarity;embedding_dim=200;entity_initializer=None;relation_initializer=None;relation_constrainer=None;regularizer=None;epochs=25;seed=42;triples=all|32790. ± 147.1|

## mind-small_enriched

Experiment ran using the MIND-small dataset with DBpedia enrichment with the following presented models and their configurations. The complete configuration can be found in `config_files/mind-small/run_mind-small.yml` and `config_files/gnns/run_gnns.yml`:

- Summarized results from `experiment_results/mind/mind-small_enriched_bPRMF.csv`, `experiment_results/mind/mind-small_enriched_cKE.csv`, `experiment_results/mind/mind-small_enriched_deep.csv` and `experiment_results/mind/mind-small_enriched_trans.csv`:

| Model | MAP@10 | nDCG@10 |
|---|---|---|
|BPRMF;embed_size=64;epoch=1000;regs[1e-05, 1e-05, 0.01]|.0000 ± .0000|.0000 ± .0000|
|CKE;epoch=1000;kge_size=64;embed_size=64;regs=[1e-05, 1e-05, 0.01];lr=0.0001|.0000 ± .0000|.0000 ± .0000|
|Node2Vec based model + cosine similarity;q=1.0;p=1.0;embedding_size=64|.1459 ± .0025|.0282 ± .0006|
|Node2Vec based model + cosine similarity;q=0.6;p=0.8;embedding_size=64|.1473 ± .0014|.0283 ± .0009|
|EPHEN based model + cosine similarity;embedding_model=sentence-transformers/all-mpnet-base-v2;embedding_model_kwargs=None;embed_with=abstract;iterations=30;mi=0.5.|.0006 ± .0012|.0002 ± .0004|
|EPHEN based model + cosine similarity;embedding_model=deepwalk_based;embedding_model_kwargs={'config': {'save_weights': True}, 'parameters': {'walk_len': 10, 'p': 1.0, 'q': 1.0, 'n_walks': 50, 'embedding_size': 64, 'epochs': 1}};embed_with=graph;iterations=30;mi=0.5.|.1447 ± .0039|.0278 ± .0009|
|TransE based model + cosine similarity;embedding_dim=150;scoring_fct_norm=1;entity_initializer=None;relation_initializer=None;relation_constrainer=None;regularizer=None;epochs=25;seed=42;triples=all|.0000 ± .0000|.0000 ± .0000|
|TransH based model + cosine similarity;embedding_dim=150;scoring_fct_norm=2;entity_initializer=None;relation_initializer=None;relation_regularizer=None;epochs=25;seed=42;triples=all|.0000 ± .0000|.0000 ± .0000|
|TransR based model + cosine similarity;embedding_dim=150;relation_dim=90;scoring_fct_norm=2;entity_initializer=None;entity_constrainer=None;relation_initializer=None;relation_constrainer=None;epochs=25;seed=42;triples=all|.0000 ± .0000|.0000 ± .0000|
|TransD based model + cosine similarity;embedding_dim=150;relation_dim=None;entity_initializer=None;entity_constrainer=None;relation_initializer=None;relation_constrainer=None;epochs=25;seed=42;triples=all|.0000 ± .0000|.0000 ± .0000|
|TuckER based model + cosine similarity;embedding_dim=200;relation_dim=None;dropout_0=0.3;dropout_1=0.4;dropout_2=0.5;apply_batch_normalization=True;relation_initializer=None;core_tensor_initializer=None;epochs=25;seed=42;triples=all|.0001 ± .0001|.0000 ± .0000|
|RESCAL based model + cosine similarity;embedding_dim=50;entity_initializer=None;relation_initializer=None;regularizer=None;epochs=25;seed=42;triples=all|.0007 ± .0000|.0002 ± .0001|
|DistMult based model + cosine similarity;embedding_dim=50;entity_initializer=None;entity_constrainer=None;relation_initializer=None;regularizer=None;epochs=25;seed=42;triples=all|.0003 ± .0001|.0001 ± .0000|
|ComplEx based model + cosine similarity;embedding_dim=100;entity_initializer=None;relation_initializer=None;regularizer=None;epochs=25;seed=42|.0000 ± .0000|.0000 ± .0000|
|RotatE based model + cosine similarity;embedding_dim=200;entity_initializer=None;relation_initializer=None;relation_constrainer=None;regularizer=None;epochs=25;seed=42;triples=all|.0001 ± .0000|.0000 ± .0000|

- Summarized execution time results from `experiment_results/mind/mind-small_enriched_bPRMF_times.csv` and `experiment_results/mind/mind-small_enriched_cKE_times.csv` (configuration: CPU: Apple M3 Ultra; RAM: 256GB; GPUs: []):

| Model | Execution Time (s) |
|---|---|
|BPRMF;embed_size=64;epoch=1000;regs[1e-05, 1e-05, 0.01]|107900. ± 716.4|
|CKE;epoch=1000;kge_size=64;embed_size=64;regs=[1e-05, 1e-05, 0.01];lr=0.0001|184500. ± 2799.|

- Summarized execution time results from `experiment_results/mind/mind-small_enriched_deep_times.csv` and `experiment_results/mind/mind-small_enriched_trans_times.csv` (configuration: CPU: AMD EPYC 7502P 32-Core Processor; RAM: 94GB; GPUs: ['NVIDIA A2']):

| Model | Execution Time (s) |
|---|---|
|Node2Vec based model + cosine similarity;q=1.0;p=1.0;embedding_size=64|918.8 ± 6.832|
|Node2Vec based model + cosine similarity;q=0.6;p=0.8;embedding_size=64|894.9 ± 24.67|
|EPHEN based model + cosine similarity;embedding_model=sentence-transformers/all-mpnet-base-v2;embedding_model_kwargs=None;embed_with=abstract;iterations=30;mi=0.5.|3972. ± 35.48|
|EPHEN based model + cosine similarity;embedding_model=deepwalk_based;embedding_model_kwargs={'config': {'save_weights': True}, 'parameters': {'walk_len': 10, 'p': 1.0, 'q': 1.0, 'n_walks': 50, 'embedding_size': 64, 'epochs': 1}};embed_with=graph;iterations=30;mi=0.5.|3794. ± 32.59|
|TransE based model + cosine similarity;embedding_dim=150;scoring_fct_norm=1;entity_initializer=None;relation_initializer=None;relation_constrainer=None;regularizer=None;epochs=25;seed=42;triples=all|22070. ± 113.5|
|TransH based model + cosine similarity;embedding_dim=150;scoring_fct_norm=2;entity_initializer=None;relation_initializer=None;relation_regularizer=None;epochs=25;seed=42;triples=all|37340. ± 159.1|
|TransR based model + cosine similarity;embedding_dim=150;relation_dim=90;scoring_fct_norm=2;entity_initializer=None;entity_constrainer=None;relation_initializer=None;relation_constrainer=None;epochs=25;seed=42;triples=all|33090. ± 151.8|
|TransD based model + cosine similarity;embedding_dim=150;relation_dim=None;entity_initializer=None;entity_constrainer=None;relation_initializer=None;relation_constrainer=None;epochs=25;seed=42;triples=all|55780. ± 212.6|
|TuckER based model + cosine similarity;embedding_dim=200;relation_dim=None;dropout_0=0.3;dropout_1=0.4;dropout_2=0.5;apply_batch_normalization=True;relation_initializer=None;core_tensor_initializer=None;epochs=25;seed=42;triples=all|41990. ± 144.6|
|RESCAL based model + cosine similarity;embedding_dim=50;entity_initializer=None;relation_initializer=None;regularizer=None;epochs=25;seed=42;triples=all|9811. ± 80.29|
|DistMult based model + cosine similarity;embedding_dim=50;entity_initializer=None;entity_constrainer=None;relation_initializer=None;regularizer=None;epochs=25;seed=42;triples=all|9044. ± 68.49|
|ComplEx based model + cosine similarity;embedding_dim=100;entity_initializer=None;relation_initializer=None;regularizer=None;epochs=25;seed=42|27260. ± 127.7|
|RotatE based model + cosine similarity;embedding_dim=200;entity_initializer=None;relation_initializer=None;relation_constrainer=None;regularizer=None;epochs=25;seed=42;triples=all|53480. ± 223.8|

## yelp

Experiment ran using the Yelp dataset with the following presented models and their configurations. The complete configuration can be found in `config_files/yelp/run_yelp.yml`:

- Summarized results from `experiment_results/yelp.csv`:

| Model | MAP@10 | nDCG@10 |
|---|---|---|
|Node2Vec based model + cosine similarity;q=1.0;p=1.0;embedding_size=64|.0169 ± .0002|.0386 ± .0004|
|Node2Vec based model + cosine similarity;q=0.6;p=0.8;embedding_size=64|.0169 ± .0003|.0385 ± .0008|
|TransE based model + cosine similarity;embedding_dim=150;scoring_fct_norm=1;entity_initializer=None;relation_initializer=None;relation_constrainer=None;regularizer=None;epochs=25;seed=42;triples=ratings|.0000 ± .0000|.0000 ± .0000|
|TransH based model + cosine similarity;embedding_dim=150;scoring_fct_norm=2;entity_initializer=None;regularizer=None;relation_initializer=None;relation_regularizer=None;epochs=25;seed=42;triples=ratings|.0001 ± .0000|.0003 ± .0000|
|TransR based model + cosine similarity;embedding_dim=150;relation_dim=90;scoring_fct_norm=2;entity_initializer=None;entity_constrainer=None;relation_initializer=None;relation_constrainer=None;epochs=25;seed=42;triples=all|.0000 ± .0000|.0000 ± .0000|
|TransD based model + cosine similarity;embedding_dim=150;relation_dim=None;entity_initializer=None;entity_constrainer=None;relation_initializer=None;relation_constrainer=None;epochs=25;seed=42;triples=ratings|.0000 ± .0000|.0000 ± .0000|
|TuckER based model + cosine similarity;embedding_dim=200;relation_dim=None;dropout_0=0.3;dropout_1=0.4;dropout_2=0.5;apply_batch_normalization=True;relation_initializer=None;core_tensor_initializer=None;epochs=25;seed=42;triples=ratings|.0000 ± .0000|.0000 ± .0000|
|RESCAL based model + cosine similarity;embedding_dim=50;entity_initializer=None;relation_initializer=None;regularizer=None;epochs=25;seed=42;triples=ratings|.0001 ± .0000|.0002 ± .0000|
|DistMult based model + cosine similarity;embedding_dim=50;entity_initializer=None;entity_constrainer=None;relation_initializer=None;regularizer=None;epochs=25;seed=42;triples=all|.0000 ± .0000|.0000 ± .0000|
|ComplEx based model + cosine similarity;embedding_dim=100;entity_initializer=None;relation_initializer=None;regularizer=None;epochs=25;seed=42|.0000 ± .0000|.0001 ± .0000|
|RotatE based model + cosine similarity;embedding_dim=200;entity_initializer=None;relation_initializer=None;relation_constrainer=None;regularizer=None;epochs=25;seed=42;triples=all|.0000 ± .0000|.0000 ± .0000|
|EPHEN based model + cosine similarity;embedding_model=sentence-transformers/all-roberta-large-v1;embedding_model_kwargs=None;embed_with=name;iterations=30;mi=0.5.|.0000 ± .0000|.0000 ± .0000|
|EPHEN based model + cosine similarity;embedding_model=deepwalk_based;embedding_model_kwargs={'config': {'save_weights': True}, 'parameters': {'walk_len': 10, 'p': 1.0, 'q': 1.0, 'n_walks': 50, 'embedding_size': 64, 'epochs': 1}};embed_with=graph;iterations=30;mi=0.5.|.0168 ± .0002|.0386 ± .0006|

- Summarized execution time results from `experiment_results/yelp_times.csv` (configuration: CPU: AMD EPYC 7502P 32-Core Processor; RAM: 94GB; GPUs: ['NVIDIA A2']):

| Model | Execution Time (s) |
|---|---|
|Node2Vec based model + cosine similarity;q=1.0;p=1.0;embedding_size=64|1307. ± 333.5|
|Node2Vec based model + cosine similarity;q=0.6;p=0.8;embedding_size=64|1418. ± 555.7|
|TransE based model + cosine similarity;embedding_dim=150;scoring_fct_norm=1;entity_initializer=None;relation_initializer=None;relation_constrainer=None;regularizer=None;epochs=25;seed=42;triples=ratings|6423. ± 1493.|
|TransH based model + cosine similarity;embedding_dim=150;scoring_fct_norm=2;entity_initializer=None;regularizer=None;relation_initializer=None;relation_regularizer=None;epochs=25;seed=42;triples=ratings|9996. ± 2949.|
|TransR based model + cosine similarity;embedding_dim=150;relation_dim=90;scoring_fct_norm=2;entity_initializer=None;entity_constrainer=None;relation_initializer=None;relation_constrainer=None;epochs=25;seed=42;triples=all|28570. ± 7317.|
|TransD based model + cosine similarity;embedding_dim=150;relation_dim=None;entity_initializer=None;entity_constrainer=None;relation_initializer=None;relation_constrainer=None;epochs=25;seed=42;triples=ratings|13660. ± 3201.|
|TuckER based model + cosine similarity;embedding_dim=200;relation_dim=None;dropout_0=0.3;dropout_1=0.4;dropout_2=0.5;apply_batch_normalization=True;relation_initializer=None;core_tensor_initializer=None;epochs=25;seed=42;triples=ratings|15840. ± 140.8|
|RESCAL based model + cosine similarity;embedding_dim=50;entity_initializer=None;relation_initializer=None;regularizer=None;epochs=25;seed=42;triples=ratings|3734. ± 163.1|
|DistMult based model + cosine similarity;embedding_dim=50;entity_initializer=None;entity_constrainer=None;relation_initializer=None;regularizer=None;epochs=25;seed=42;triples=all|7292. ± 215.3|
|ComplEx based model + cosine similarity;embedding_dim=100;entity_initializer=None;relation_initializer=None;regularizer=None;epochs=25;seed=42|6906. ± 406.8|
|RotatE based model + cosine similarity;embedding_dim=200;entity_initializer=None;relation_initializer=None;relation_constrainer=None;regularizer=None;epochs=25;seed=42;triples=all|41120. ± 231.1|
|EPHEN based model + cosine similarity;embedding_model=sentence-transformers/all-roberta-large-v1;embedding_model_kwargs=None;embed_with=name;iterations=30;mi=0.5.|8068. ± 75.83|
|EPHEN based model + cosine similarity;embedding_model=deepwalk_based;embedding_model_kwargs={'config': {'save_weights': True}, 'parameters': {'walk_len': 10, 'p': 1.0, 'q': 1.0, 'n_walks': 50, 'embedding_size': 64, 'epochs': 1}};embed_with=graph;iterations=30;mi=0.5.|4244. ± 140.0|

## amazon-video_games-5

Experiment ran using the Amazon Video Games dataset with the following presented models and their configurations. The complete configuration can be found in `config_files/amazon/run_amazon-video_games-5.yml`:

- Summarized results from `experiment_results/amazon-video_games-5.csv`:

| Model | MAP@5 | nDCG@5 |
|---|---|---|
|Node2Vec based model + cosine similarity;q=1.0;p=1.0;embedding_size=64|.0280 ± .0004|.0367 ± .0006|
|Node2Vec based model + cosine similarity;q=0.6;p=0.8;embedding_size=64|.0278 ± .0005|.0366 ± .0006|
|TransE based model + cosine similarity;embedding_dim=150;scoring_fct_norm=1;entity_initializer=None;relation_initializer=None;relation_constrainer=None;regularizer=None;epochs=25;seed=42;triples=ratings|.0001 ± .0000|.0002 ± .0000|
|TransH based model + cosine similarity;embedding_dim=150;scoring_fct_norm=2;entity_initializer=None;regularizer=None;relation_initializer=None;relation_regularizer=None;epochs=25;seed=42;triples=ratings|.0000 ± .0000|.0001 ± .0000|
|TransR based model + cosine similarity;embedding_dim=150;relation_dim=90;scoring_fct_norm=2;entity_initializer=None;entity_constrainer=None;relation_initializer=None;relation_constrainer=None;epochs=25;seed=42;triples=all|.0001 ± .0000|.0001 ± .0000|
|TransD based model + cosine similarity;embedding_dim=150;relation_dim=None;entity_initializer=None;entity_constrainer=None;relation_initializer=None;relation_constrainer=None;epochs=25;seed=42;triples=ratings|.0001 ± .0000|.0001 ± .0000|
|TuckER based model + cosine similarity;embedding_dim=200;relation_dim=None;dropout_0=0.3;dropout_1=0.4;dropout_2=0.5;apply_batch_normalization=True;relation_initializer=None;core_tensor_initializer=None;epochs=25;seed=42;triples=ratings|.0001 ± .0000|.0001 ± .0000|
|RESCAL based model + cosine similarity;embedding_dim=50;entity_initializer=None;relation_initializer=None;regularizer=None;epochs=25;seed=42;triples=ratings|.0001 ± .0000|.0001 ± .0000|
|DistMult based model + cosine similarity;embedding_dim=50;entity_initializer=None;entity_constrainer=None;relation_initializer=None;regularizer=None;epochs=25;seed=42;triples=all|.0001 ± .0000|.0002 ± .0000|
|ComplEx based model + cosine similarity;embedding_dim=100;entity_initializer=None;relation_initializer=None;regularizer=None;epochs=25;seed=42|.0001 ± .0000|.0002 ± .0000|
|RotatE based model + cosine similarity;embedding_dim=200;entity_initializer=None;relation_initializer=None;relation_constrainer=None;regularizer=None;epochs=25;seed=42;triples=all|.0001 ± .0000|.0002 ± .0000|
|EPHEN based model + cosine similarity;embedding_model=sentence-transformers/all-roberta-large-v1;embedding_model_kwargs=None;embed_with=description;iterations=30;mi=0.5.|.0002 ± .0001|.0003 ± .0001|
|EPHEN based model + cosine similarity;embedding_model=deepwalk_based;embedding_model_kwargs={'config': {'save_weights': True}, 'parameters': {'walk_len': 10, 'p': 1.0, 'q': 1.0, 'n_walks': 50, 'embedding_size': 64, 'epochs': 1}};embed_with=graph;iterations=30;mi=0.5.|.0280 ± .0008|.0367 ± .0007|

- Summarized execution time results from `experiment_results/amazon-video_games-5_times.csv` (configuration: CPU: AMD EPYC 7502P 32-Core Processor; RAM: 94GB; GPUs: ['NVIDIA A2']):

| Model | Execution Time (s) |
|---|---|
|Node2Vec based model + cosine similarity;q=1.0;p=1.0;embedding_size=64|740.5 ± 18.09|
|Node2Vec based model + cosine similarity;q=0.6;p=0.8;embedding_size=64|736.7 ± 19.41|
|TransE based model + cosine similarity;embedding_dim=150;scoring_fct_norm=1;entity_initializer=None;relation_initializer=None;relation_constrainer=None;regularizer=None;epochs=25;seed=42;triples=ratings|570.4 ± 46.34|
|TransH based model + cosine similarity;embedding_dim=150;scoring_fct_norm=2;entity_initializer=None;regularizer=None;relation_initializer=None;relation_regularizer=None;epochs=25;seed=42;triples=ratings|862.5 ± 56.28|
|TransR based model + cosine similarity;embedding_dim=150;relation_dim=90;scoring_fct_norm=2;entity_initializer=None;entity_constrainer=None;relation_initializer=None;relation_constrainer=None;epochs=25;seed=42;triples=all|11120. ± 119.3|
|TransD based model + cosine similarity;embedding_dim=150;relation_dim=None;entity_initializer=None;entity_constrainer=None;relation_initializer=None;relation_constrainer=None;epochs=25;seed=42;triples=ratings|1192. ± 69.81|
|TuckER based model + cosine similarity;embedding_dim=200;relation_dim=None;dropout_0=0.3;dropout_1=0.4;dropout_2=0.5;apply_batch_normalization=True;relation_initializer=None;core_tensor_initializer=None;epochs=25;seed=42;triples=ratings|2375. ± 95.82|
|RESCAL based model + cosine similarity;embedding_dim=50;entity_initializer=None;relation_initializer=None;regularizer=None;epochs=25;seed=42;triples=ratings|473.3 ± 42.67|
|DistMult based model + cosine similarity;embedding_dim=50;entity_initializer=None;entity_constrainer=None;relation_initializer=None;regularizer=None;epochs=25;seed=42;triples=all|2966. ± 58.25|
|ComplEx based model + cosine similarity;embedding_dim=100;entity_initializer=None;relation_initializer=None;regularizer=None;epochs=25;seed=42|726.1 ± 57.64|
|RotatE based model + cosine similarity;embedding_dim=200;entity_initializer=None;relation_initializer=None;relation_constrainer=None;regularizer=None;epochs=25;seed=42;triples=all|18210. ± 164.9|
|EPHEN based model + cosine similarity;embedding_model=sentence-transformers/all-roberta-large-v1;embedding_model_kwargs=None;embed_with=description;iterations=30;mi=0.5.|2763. ± 65.41|
|EPHEN based model + cosine similarity;embedding_model=deepwalk_based;embedding_model_kwargs={'config': {'save_weights': True}, 'parameters': {'walk_len': 10, 'p': 1.0, 'q': 1.0, 'n_walks': 50, 'embedding_size': 64, 'epochs': 1}};embed_with=graph;iterations=30;mi=0.5.|1963. ± 24.11|

# Embedding Dimension Ablation

## ml-100k gnn_embedding

Ablation experiment changing the embedding dimension (`gnn_embedding`) on the MovieLens-100k dataset. The complete configuration can be found in `config_files/kge_parameters/gnn_embedding-1.yml`, and the full results besides averages and standard deviations can be found in `experiment_results/kge_parameters/ml-100k_gnn_embedding-1.csv`:

| Model | MAP@10 | nDCG@10 | Precision@10 | Recall@10 | F-score@10 |
|---|---|---|---|---|---|
|CKE;epoch=1000;kge_size=64;embed_size=64;regs=[1e-05, 1e-05, 0.01];lr=0.0001|.0169 ± .0007|.0382 ± .0015|.0421 ± .0019|.0274 ± .0013|.0332 ± .0014|
|KGAT;n_layers=3;adj_type=si;adj_uni_type=sum;alg_typebi|.0179 ± .0012|.0407 ± .0022|.0438 ± .0022|.0284 ± .0014|.0345 ± .0015|

Ablation experiment changing the embedding dimension (`gnn_embedding`) on the MovieLens-100k dataset. The complete configuration can be found in `config_files/kge_parameters/gnn_embedding-2.yml`, and the full results besides averages and standard deviations can be found in `experiment_results/kge_parameters/ml-100k_gnn_embedding-2.csv`:

| Model | MAP@10 | nDCG@10 | Precision@10 | Recall@10 | F-score@10 |
|---|---|---|---|---|---|
|CKE;epoch=1000;kge_size=64;embed_size=32;regs=[1e-05, 1e-05, 0.01];lr=0.0001|.0171 ± .0015|.0392 ± .0024|.0440 ± .0023|.0291 ± .0016|.0350 ± .0018|
|KGAT;n_layers=3;adj_type=si;adj_uni_type=sum;alg_typebi|.0179 ± .0009|.0411 ± .0016|.0459 ± .0020|.0310 ± .0009|.0370 ± .0012|

## ml-100k kge_embedding

Ablation experiment changing the embedding dimension (`kge_embedding`) on the MovieLens-100k dataset. The complete configuration can be found in `config_files/kge_parameters/kge_embedding-1.yml`, and the full results besides averages and standard deviations can be found in `experiment_results/kge_parameters/ml-100k_kge_embedding-1.csv`:

| Model | MAP@10 | nDCG@10 | Precision@10 | Recall@10 | F-score@10 |
|---|---|---|---|---|---|
|TransE based model + cosine similarity;embedding_dim=150;scoring_fct_norm=1;entity_initializer=None;relation_initializer=None;relation_constrainer=None;regularizer=None;epochs=25;seed=42;triples=all|.0032 ± .0003|.0078 ± .0006|.0097 ± .0006|.0050 ± .0005|.0066 ± .0006|
|TransH based model + cosine similarity;embedding_dim=150;scoring_fct_norm=2;entity_initializer=None;relation_initializer=None;relation_regularizer=None;epochs=25;seed=42;triples=all|.0046 ± .0005|.0110 ± .0013|.0137 ± .0007|.0064 ± .0007|.0088 ± .0008|
|TransR based model + cosine similarity;embedding_dim=150;relation_dim=90;scoring_fct_norm=2;entity_initializer=None;entity_constrainer=None;relation_initializer=None;relation_constrainer=None;epochs=25;seed=42;triples=all|.0013 ± .0002|.0030 ± .0006|.0041 ± .0005|.0021 ± .0005|.0028 ± .0005|
|TransD based model + cosine similarity;embedding_dim=150;relation_dim=None;entity_initializer=None;entity_constrainer=None;relation_initializer=None;relation_constrainer=None;epochs=25;seed=42;triples=all|.0043 ± .0005|.0103 ± .0009|.0124 ± .0013|.0065 ± .0005|.0085 ± .0007|
|TuckER based model + cosine similarity;embedding_dim=200;relation_dim=None;dropout_0=0.3;dropout_1=0.4;dropout_2=0.5;apply_batch_normalization=True;relation_initializer=None;core_tensor_initializer=None;epochs=25;seed=42;triples=all|.0030 ± .0002|.0071 ± .0006|.0096 ± .0010|.0035 ± .0003|.0051 ± .0004|
|RESCAL based model + cosine similarity;embedding_dim=50;entity_initializer=None;relation_initializer=None;regularizer=None;epochs=25;seed=42;triples=all|.0049 ± .0004|.0116 ± .0009|.0149 ± .0006|.0061 ± .0005|.0086 ± .0006|
|DistMult based model + cosine similarity;embedding_dim=50;entity_initializer=None;entity_constrainer=None;relation_initializer=None;regularizer=None;epochs=25;seed=42;triples=all|.0044 ± .0003|.0112 ± .0006|.0141 ± .0005|.0060 ± .0003|.0084 ± .0003|
|ComplEx based model + cosine similarity;embedding_dim=100;entity_initializer=None;relation_initializer=None;regularizer=None;epochs=25;seed=42|.0048 ± .0005|.0114 ± .0009|.0141 ± .0012|.0064 ± .0005|.0088 ± .0007|
|RotatE based model + cosine similarity;embedding_dim=200;entity_initializer=None;relation_initializer=None;relation_constrainer=None;regularizer=None;epochs=25;seed=42;triples=all|.0042 ± .0005|.0103 ± .0014|.0133 ± .0013|.0064 ± .0010|.0087 ± .0012|

Ablation experiment changing the embedding dimension (`kge_embedding`) on the MovieLens-100k dataset. The complete configuration can be found in `config_files/kge_parameters/kge_embedding-2.yml`, and the full results besides averages and standard deviations can be found in `experiment_results/kge_parameters/ml-100k_kge_embedding-2.csv`:

| Model | MAP@10 | nDCG@10 | Precision@10 | Recall@10 | F-score@10 |
|---|---|---|---|---|---|
|TransE based model + cosine similarity;embedding_dim=75;scoring_fct_norm=1;entity_initializer=None;relation_initializer=None;relation_constrainer=None;regularizer=None;epochs=25;seed=42;triples=all|.0032 ± .0005|.0076 ± .0009|.0094 ± .0010|.0046 ± .0006|.0062 ± .0006|
|TransH based model + cosine similarity;embedding_dim=75;scoring_fct_norm=2;entity_initializer=None;relation_initializer=None;relation_regularizer=None;epochs=25;seed=42;triples=all|.0039 ± .0003|.0093 ± .0009|.0117 ± .0012|.0056 ± .0009|.0076 ± .0010|
|TransR based model + cosine similarity;embedding_dim=75;relation_dim=90;scoring_fct_norm=2;entity_initializer=None;entity_constrainer=None;relation_initializer=None;relation_constrainer=None;epochs=25;seed=42;triples=all|.0011 ± .0002|.0029 ± .0006|.0039 ± .0006|.0021 ± .0005|.0027 ± .0005|
|TransD based model + cosine similarity;embedding_dim=75;relation_dim=None;entity_initializer=None;entity_constrainer=None;relation_initializer=None;relation_constrainer=None;epochs=25;seed=42;triples=all|.0047 ± .0002|.0111 ± .0006|.0136 ± .0002|.0067 ± .0004|.0090 ± .0004|
|TuckER based model + cosine similarity;embedding_dim=100;relation_dim=None;dropout_0=0.3;dropout_1=0.4;dropout_2=0.5;apply_batch_normalization=True;relation_initializer=None;core_tensor_initializer=None;epochs=25;seed=42;triples=all|.0022 ± .0004|.0055 ± .0006|.0076 ± .0009|.0029 ± .0003|.0042 ± .0004|
|RESCAL based model + cosine similarity;embedding_dim=25;entity_initializer=None;relation_initializer=None;regularizer=None;epochs=25;seed=42;triples=all|.0049 ± .0006|.0118 ± .0013|.0148 ± .0014|.0068 ± .0012|.0093 ± .0014|
|DistMult based model + cosine similarity;embedding_dim=25;entity_initializer=None;entity_constrainer=None;relation_initializer=None;regularizer=None;epochs=25;seed=42;triples=all|.0042 ± .0005|.0104 ± .0007|.0131 ± .0008|.0059 ± .0009|.0081 ± .0009|
|ComplEx based model + cosine similarity;embedding_dim=50;entity_initializer=None;relation_initializer=None;regularizer=None;epochs=25;seed=42|.0054 ± .0003|.0126 ± .0011|.0149 ± .0015|.0069 ± .0007|.0095 ± .0009|
|RotatE based model + cosine similarity;embedding_dim=100;entity_initializer=None;relation_initializer=None;relation_constrainer=None;regularizer=None;epochs=25;seed=42;triples=all|.0043 ± .0004|.0104 ± .0008|.0131 ± .0011|.0060 ± .0010|.0082 ± .0011|

## ml-100k kge_enriched_embedding

Ablation experiment changing the embedding dimension (`kge_enriched_embedding`) on the MovieLens-100k dataset. The complete configuration can be found in `config_files/kge_parameters/kge_enriched_embedding-1.yml`, and the full results besides averages and standard deviations can be found in `experiment_results/kge_parameters/ml-100k_kge_enriched_embedding-1.csv`:

| Model | MAP@10 | nDCG@10 | Precision@10 | Recall@10 | F-score@10 |
|---|---|---|---|---|---|
|TransE based model + cosine similarity;embedding_dim=150;scoring_fct_norm=1;entity_initializer=None;relation_initializer=None;relation_constrainer=None;regularizer=None;epochs=25;seed=42;triples=all|.0033 ± .0005|.0076 ± .0008|.0101 ± .0009|.0046 ± .0005|.0063 ± .0006|
|TransH based model + cosine similarity;embedding_dim=150;scoring_fct_norm=2;entity_initializer=None;relation_initializer=None;relation_regularizer=None;epochs=25;seed=42;triples=all|.0041 ± .0004|.0100 ± .0009|.0126 ± .0010|.0061 ± .0006|.0082 ± .0007|
|TransR based model + cosine similarity;embedding_dim=150;relation_dim=90;scoring_fct_norm=2;entity_initializer=None;entity_constrainer=None;relation_initializer=None;relation_constrainer=None;epochs=25;seed=42;triples=all|.0012 ± .0003|.0030 ± .0007|.0034 ± .0004|.0021 ± .0004|.0026 ± .0005|
|TransD based model + cosine similarity;embedding_dim=150;relation_dim=None;entity_initializer=None;entity_constrainer=None;relation_initializer=None;relation_constrainer=None;epochs=25;seed=42;triples=all|.0050 ± .0005|.0122 ± .0010|.0146 ± .0010|.0069 ± .0005|.0094 ± .0006|
|TuckER based model + cosine similarity;embedding_dim=200;relation_dim=None;dropout_0=0.3;dropout_1=0.4;dropout_2=0.5;apply_batch_normalization=True;relation_initializer=None;core_tensor_initializer=None;epochs=25;seed=42;triples=all|.0024 ± .0003|.0059 ± .0006|.0081 ± .0006|.0036 ± .0003|.0049 ± .0002|
|RESCAL based model + cosine similarity;embedding_dim=50;entity_initializer=None;relation_initializer=None;regularizer=None;epochs=25;seed=42;triples=all|.0057 ± .0008|.0130 ± .0017|.0154 ± .0017|.0070 ± .0007|.0097 ± .0009|
|DistMult based model + cosine similarity;embedding_dim=50;entity_initializer=None;entity_constrainer=None;relation_initializer=None;regularizer=None;epochs=25;seed=42;triples=all|.0034 ± .0002|.0082 ± .0002|.0105 ± .0007|.0053 ± .0006|.0070 ± .0005|
|ComplEx based model + cosine similarity;embedding_dim=100;entity_initializer=None;relation_initializer=None;regularizer=None;epochs=25;seed=42|.0046 ± .0004|.0111 ± .0008|.0141 ± .0008|.0059 ± .0007|.0083 ± .0007|
|RotatE based model + cosine similarity;embedding_dim=200;entity_initializer=None;relation_initializer=None;relation_constrainer=None;regularizer=None;epochs=25;seed=42;triples=all|.0040 ± .0004|.0096 ± .0010|.0123 ± .0012|.0054 ± .0009|.0075 ± .0011|

Ablation experiment changing the embedding dimension (`kge_enriched_embedding`) on the MovieLens-100k dataset. The complete configuration can be found in `config_files/kge_parameters/kge_enriched_embedding-2.yml`, and the full results besides averages and standard deviations can be found in `experiment_results/kge_parameters/ml-100k_kge_enriched_embedding-2.csv`:

| Model | MAP@10 | nDCG@10 | Precision@10 | Recall@10 | F-score@10 |
|---|---|---|---|---|---|
|TransE based model + cosine similarity;embedding_dim=75;scoring_fct_norm=1;entity_initializer=None;relation_initializer=None;relation_constrainer=None;regularizer=None;epochs=25;seed=42;triples=all|.0038 ± .0006|.0089 ± .0008|.0116 ± .0010|.0052 ± .0005|.0072 ± .0006|
|TransH based model + cosine similarity;embedding_dim=75;scoring_fct_norm=2;entity_initializer=None;relation_initializer=None;relation_regularizer=None;epochs=25;seed=42;triples=all|.0036 ± .0002|.0085 ± .0005|.0112 ± .0006|.0050 ± .0006|.0069 ± .0006|
|TransR based model + cosine similarity;embedding_dim=75;relation_dim=90;scoring_fct_norm=2;entity_initializer=None;entity_constrainer=None;relation_initializer=None;relation_constrainer=None;epochs=25;seed=42;triples=all|.0013 ± .0003|.0033 ± .0005|.0046 ± .0005|.0021 ± .0005|.0029 ± .0006|
|TransD based model + cosine similarity;embedding_dim=75;relation_dim=None;entity_initializer=None;entity_constrainer=None;relation_initializer=None;relation_constrainer=None;epochs=25;seed=42;triples=all|.0049 ± .0007|.0117 ± .0015|.0146 ± .0012|.0068 ± .0007|.0093 ± .0009|
|TuckER based model + cosine similarity;embedding_dim=100;relation_dim=None;dropout_0=0.3;dropout_1=0.4;dropout_2=0.5;apply_batch_normalization=True;relation_initializer=None;core_tensor_initializer=None;epochs=25;seed=42;triples=all|.0018 ± .0003|.0043 ± .0004|.0063 ± .0007|.0024 ± .0004|.0035 ± .0005|
|RESCAL based model + cosine similarity;embedding_dim=25;entity_initializer=None;relation_initializer=None;regularizer=None;epochs=25;seed=42;triples=all|.0039 ± .0008|.0096 ± .0016|.0128 ± .0015|.0054 ± .0005|.0076 ± .0008|
|DistMult based model + cosine similarity;embedding_dim=25;entity_initializer=None;entity_constrainer=None;relation_initializer=None;regularizer=None;epochs=25;seed=42;triples=all|.0028 ± .0003|.0069 ± .0005|.0085 ± .0009|.0046 ± .0002|.0059 ± .0002|
|ComplEx based model + cosine similarity;embedding_dim=50;entity_initializer=None;relation_initializer=None;regularizer=None;epochs=25;seed=42|.0045 ± .0003|.0107 ± .0008|.0135 ± .0011|.0063 ± .0007|.0086 ± .0008|
|RotatE based model + cosine similarity;embedding_dim=100;entity_initializer=None;relation_initializer=None;relation_constrainer=None;regularizer=None;epochs=25;seed=42;triples=all|.0043 ± .0004|.0100 ± .0009|.0123 ± .0013|.0053 ± .0008|.0074 ± .0010|
