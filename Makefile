# FranKGraphBench -- Makefile
#
# Convenience `make` targets that wrap the command-line tools shipped with
# the package, plus the docs results generator. This Makefile is a secondary
# option: the CLIs are the primary interface (see the docs for full usage),
# and these targets just bundle the common invocations. Run them from the
# repository root (where this Makefile lives):
#
#     make <target>
#
# The targets invoke the console-script CLI commands installed by
# `pip install .` (or `pip install frankgraphbench`):
#     data_integration   framework   chart_generation
# Activate the environment where the package is installed before running.
#
# Raw datasets are downloaded first with the bash scripts under `datasets/`
# (e.g. `cd datasets && bash ml-100k.sh`). The targets below then convert,
# map and enrich those downloads into `datasets/<dataset>/processed/`.

# ---------------------------------------------------------------------------
# Dataset creation: convert the raw datasets and (where supported) map their
# items to DBpedia URIs with the data_integration CLI.
#
# Flags: -ci convert items, -cu convert users, -cr convert ratings,
#        -cs convert social links, -map map items with DBpedia.
# Use -w <n> to choose the number of parallel SPARQL-query workers.
# ---------------------------------------------------------------------------

ml-100k:
	data_integration -d 'ml-100k' -i 'datasets/ml-100k' -o 'datasets/ml-100k/processed' \
		-ci -cu -cr -map -w 4

ml-1m:
	data_integration -d 'ml-1m' -i 'datasets/ml-1m' -o 'datasets/ml-1m/processed' \
		-ci -cu -cr -map -w 4

lastfm:
	data_integration -d 'lastfm' -i 'datasets/lastfm' -o 'datasets/lastfm/processed' \
		-ci -cu -cr -cs

book-crossing:
	data_integration -d 'book-crossing' -i 'datasets/book-crossing' -o 'datasets/book-crossing/processed' \
		-ci -map -w 4

steam:
	data_integration -d 'steam' -i 'datasets/steam' -o 'datasets/steam/processed' \
		-ci -map -w 4

douban-movie:
	data_integration -d 'douban-movie' -i 'datasets/douban-movie' -o 'datasets/douban-movie/processed' \
		-ci -cu -cr -map -w 4

mind-small:
	data_integration -d 'mind-small' -i 'datasets/mind-small' -o 'datasets/mind-small/processed' \
		-ci -cu -cr -map -w 4

chembl-trypanosoma:
	data_integration -d 'chembl-trypanosoma' -i 'datasets/chembl-trypanosoma' -o 'datasets/chembl-trypanosoma/processed' \
		-ci -cu -cr -map -w 4

chembl-leishmania:
	data_integration -d 'chembl-leishmania' -i 'datasets/chembl-leishmania' -o 'datasets/chembl-leishmania/processed' \
		-ci -cu -cr -map -w 4

# Conversion-only datasets (no DBpedia mapping step available).
yelp:
	data_integration -d 'yelp' -i 'datasets/yelp' -o 'datasets/yelp/processed' \
		-ci -cu -cr -cs

amazon-video_games-5:
	data_integration -d 'amazon-video_games-5' -i 'datasets/amazon-video_games-5' -o 'datasets/amazon-video_games-5/processed' \
		-ci -cu -cr

acl:
	data_integration -d 'acl' -i 'datasets/acl' -o 'datasets/acl/processed' \
		-ci -cu -cr

arxiv:
	data_integration -d 'arxiv' -i 'datasets/arxiv' -o 'datasets/arxiv/processed' \
		-ci -cu -cr

peerread:
	data_integration -d 'peerread' -i 'datasets/peerread' -o 'datasets/peerread/processed' \
		-ci -cu -cr

refseer:
	data_integration -d 'refseer' -i 'datasets/refseer' -o 'datasets/refseer/processed' \
		-ci -cu -cr

# ---------------------------------------------------------------------------
# Enriching: enrich the mapped datasets with the data_integration CLI.
# Requires the dataset to have been mapped first (the <dataset> targets above).
# mind-small is enriched from its own title/abstract entity annotations and
# the CHEMBL datasets from the CoCoNut natural-products dataset, not DBpedia.
# ---------------------------------------------------------------------------

enrich_ml-100k:
	data_integration -d 'ml-100k' -i 'datasets/ml-100k' -o 'datasets/ml-100k/processed' \
		-enrich -w 4

enrich_ml-1m:
	data_integration -d 'ml-1m' -i 'datasets/ml-1m' -o 'datasets/ml-1m/processed' \
		-enrich -w 4

enrich_lastfm:
	data_integration -d 'lastfm' -i 'datasets/lastfm' -o 'datasets/lastfm/processed' \
		-enrich -w 1

enrich_douban-movie:
	data_integration -d 'douban-movie' -i 'datasets/douban-movie' -o 'datasets/douban-movie/processed' \
		-enrich -w 4

enrich_mind-small:
	data_integration -d 'mind-small' -i 'datasets/mind-small' -o 'datasets/mind-small/processed' \
		-enrich -w 4

enrich_chembl-trypanosoma:
	data_integration -d 'chembl-trypanosoma' -i 'datasets/chembl-trypanosoma' -o 'datasets/chembl-trypanosoma/processed' \
		-enrich -w 4

enrich_chembl-leishmania:
	data_integration -d 'chembl-leishmania' -i 'datasets/chembl-leishmania' -o 'datasets/chembl-leishmania/processed' \
		-enrich -w 4

# ---------------------------------------------------------------------------
# Experiments: run the framework CLI with one of the .yml config files under
# config_files/. Each target's short description says what the experiment
# does; the config file it runs is in the comment too.
# ---------------------------------------------------------------------------

# Quick tests (ml-100k, DBpedia-enriched, deepwalk-based)
experiment-ml-100k-deepwalk:  # deepwalk on enriched ml-100k, 5-fold user split, MAP/nDCG@10 (config_files/test.yml)
	framework -c 'config_files/test.yml'

experiment-ml-100k-f-score:   # deepwalk on enriched ml-100k with precision/recall/F-score@10 metrics (config_files/test_f-score.yml)
	framework -c 'config_files/test_f-score.yml'

# MovieLens -- knowledge graph embedding (KGE) models
experiment-ml-100k:           # KGE models (TransE/H/R/D, tuckER, rESCAL, DistMult, ComplEx, rotatE) on ml-100k (config_files/movielens/run_ml-100k.yml)
	framework -c 'config_files/movielens/run_ml-100k.yml'

experiment-ml-100k-enriched:  # same KGE models on DBpedia-enriched ml-100k (config_files/movielens/run_ml-100k_enriched.yml)
	framework -c 'config_files/movielens/run_ml-100k_enriched.yml'

experiment-ml-1m:             # KGE models on ml-1m (config_files/movielens/run_ml-1m.yml)
	framework -c 'config_files/movielens/run_ml-1m.yml'

experiment-ml-1m-enriched:    # KGE models on DBpedia-enriched ml-1m (config_files/movielens/run_ml-1m_enriched.yml)
	framework -c 'config_files/movielens/run_ml-1m_enriched.yml'

# LastFM -- KGE models
experiment-lastfm:            # KGE models on lastfm (config_files/lastfm/run_lastfm.yml)
	framework -c 'config_files/lastfm/run_lastfm.yml'

experiment-lastfm-enriched:   # KGE models on DBpedia-enriched lastfm (config_files/lastfm/run_lastfm_enriched.yml)
	framework -c 'config_files/lastfm/run_lastfm_enriched.yml'

# Douban Movie
experiment-douban-movie:          # KGE models on douban-movie (config_files/douban/run_douban-movie.yml)
	framework -c 'config_files/douban/run_douban-movie.yml'

experiment-douban-movie-enriched: # KGE models on DBpedia-enriched douban-movie (config_files/douban/run_douban-movie_enriched.yml)
	framework -c 'config_files/douban/run_douban-movie_enriched.yml'

experiment-douban-movie-gnns:     # GNN models (bPRMF, cFKG, cKE, kGAT) on douban-movie (config_files/douban/run_gnns_douban-movie.yml)
	framework -c 'config_files/douban/run_gnns_douban-movie.yml'

experiment-douban-movie-deepwalk: # deepwalk on douban-movie (config_files/douban/test_douban-movie.yml)
	framework -c 'config_files/douban/test_douban-movie.yml'

# Yelp
experiment-yelp:             # deepwalk + KGE + ePHEN on yelp (config_files/yelp/run_yelp.yml)
	framework -c 'config_files/yelp/run_yelp.yml'

experiment-yelp-deepwalk:    # deepwalk on yelp (config_files/yelp/test_yelp.yml)
	framework -c 'config_files/yelp/test_yelp.yml'

# Amazon Video Games
experiment-amazon-video_games-5:         # deepwalk + KGE + ePHEN on amazon-video_games-5 (config_files/amazon/run_amazon-video_games-5.yml)
	framework -c 'config_files/amazon/run_amazon-video_games-5.yml'

experiment-amazon-video_games-5-transE:  # single-model TransE on amazon-video_games-5 (config_files/amazon/test_amazon-video_games5.yml)
	framework -c 'config_files/amazon/test_amazon-video_games5.yml'

# MIND-small
experiment-mind-small:        # KGE models on MIND-enriched mind-small (config_files/mind-small/run_mind-small.yml)
	framework -c 'config_files/mind-small/run_mind-small.yml'

experiment-mind-small-gnns:   # cKE GNN on mind-small (config_files/mind-small/run_mind-small_gnns.yml)
	framework -c 'config_files/mind-small/run_mind-small_gnns.yml'

experiment-mind-small-deepwalk: # deepwalk on mind-small (config_files/mind-small/test_mind-small.yml)
	framework -c 'config_files/mind-small/test_mind-small.yml'

# Graph neural networks (GNNs)
experiment-gnns-lastfm:       # GNN models (bPRMF, cFKG, cKE, kGAT) on lastfm (config_files/gnns/run_gnns.yml)
	framework -c 'config_files/gnns/run_gnns.yml'

experiment-coLaKG:            # coLaKG (LLM-based GNN) on DBpedia-enriched ml-100k (config_files/gnns/run_coLaKG.yml)
	framework -c 'config_files/gnns/run_coLaKG.yml'

experiment-gnn-bPRMF:         # single-model bPRMF test on ml-100k (config_files/gnns/test_bPRMF.yml)
	framework -c 'config_files/gnns/test_bPRMF.yml'

experiment-gnn-cFKG:          # single-model cFKG test on ml-100k (config_files/gnns/test_cFKG.yml)
	framework -c 'config_files/gnns/test_cFKG.yml'

experiment-gnn-cKE:           # single-model cKE test on ml-100k (config_files/gnns/test_cKE.yml)
	framework -c 'config_files/gnns/test_cKE.yml'

experiment-gnn-coLaKG:        # single-model coLaKG test on ml-100k (config_files/gnns/test_coLaKG.yml)
	framework -c 'config_files/gnns/test_coLaKG.yml'

experiment-gnn-entity2rec:    # single-model entity2rec test on ml-100k (config_files/gnns/test_entity2rec.yml)
	framework -c 'config_files/gnns/test_entity2rec.yml'

experiment-gnn-kGAT:          # single-model kGAT test on ml-100k (config_files/gnns/test_kGAT.yml)
	framework -c 'config_files/gnns/test_kGAT.yml'

# KGE single-model tests on ml-100k
experiment-kge-transE:        # TransE on ml-100k (config_files/kge/test_transE.yml)
	framework -c 'config_files/kge/test_transE.yml'

experiment-kge-transH:        # TransH on ml-100k (config_files/kge/test_transH.yml)
	framework -c 'config_files/kge/test_transH.yml'

experiment-kge-transR:        # TransR on ml-100k (config_files/kge/test_transR.yml)
	framework -c 'config_files/kge/test_transR.yml'

experiment-kge-transD:        # TransD on ml-100k (config_files/kge/test_transD.yml)
	framework -c 'config_files/kge/test_transD.yml'

experiment-kge-tuckER:        # tuckER on ml-100k (config_files/kge/test_tuckER.yml)
	framework -c 'config_files/kge/test_tuckER.yml'

experiment-kge-rESCAL:        # rESCAL on ml-100k (config_files/kge/test_rESCAL.yml)
	framework -c 'config_files/kge/test_rESCAL.yml'

experiment-kge-distMult:      # DistMult on ml-100k (config_files/kge/test_distMult.yml)
	framework -c 'config_files/kge/test_distMult.yml'

experiment-kge-complEx:       # ComplEx on ml-100k (config_files/kge/test_complEx.yml)
	framework -c 'config_files/kge/test_complEx.yml'

experiment-kge-rotatE:        # rotatE on ml-100k (config_files/kge/test_rotatE.yml)
	framework -c 'config_files/kge/test_rotatE.yml'

experiment-kge-ephen:         # ePHEN (text-embedded) on ml-100k (config_files/kge/test_ePHEN.yml)
	framework -c 'config_files/kge/test_ePHEN.yml'

experiment-kge-ephen-graph:   # ePHEN (graph-embedded) on ml-100k (config_files/kge/test_ePHEN_graph.yml)
	framework -c 'config_files/kge/test_ePHEN_graph.yml'

# Embedding-dimension ablation studies on ml-100k
experiment-ablation-kge-1:           # KGE embedding-dimension ablation, variant 1 (config_files/kge_parameters/kge_embedding-1.yml)
	framework -c 'config_files/kge_parameters/kge_embedding-1.yml'

experiment-ablation-kge-2:           # KGE embedding-dimension ablation, variant 2 (config_files/kge_parameters/kge_embedding-2.yml)
	framework -c 'config_files/kge_parameters/kge_embedding-2.yml'

experiment-ablation-kge-enriched-1:  # KGE embedding-dimension ablation on enriched ml-100k, variant 1 (config_files/kge_parameters/kge_enriched_embedding-1.yml)
	framework -c 'config_files/kge_parameters/kge_enriched_embedding-1.yml'

experiment-ablation-kge-enriched-2:  # KGE embedding-dimension ablation on enriched ml-100k, variant 2 (config_files/kge_parameters/kge_enriched_embedding-2.yml)
	framework -c 'config_files/kge_parameters/kge_enriched_embedding-2.yml'

experiment-ablation-gnn-1:           # GNN embedding-dimension ablation, variant 1 (config_files/kge_parameters/gnn_embedding-1.yml)
	framework -c 'config_files/kge_parameters/gnn_embedding-1.yml'

experiment-ablation-gnn-2:           # GNN embedding-dimension ablation, variant 2 (config_files/kge_parameters/gnn_embedding-2.yml)
	framework -c 'config_files/kge_parameters/gnn_embedding-2.yml'

# Citation datasets -- deepwalk-based experiments
experiment-citation-acl:       # deepwalk on the acl citation dataset (config_files/citation/test_acl_walk.yml)
	framework -c 'config_files/citation/test_acl_walk.yml'

experiment-citation-arxiv:     # deepwalk on the arxiv citation dataset (config_files/citation/test_arxiv_walk.yml)
	framework -c 'config_files/citation/test_arxiv_walk.yml'

experiment-citation-peerread:  # deepwalk on the peerread citation dataset (config_files/citation/test_peerread_walk.yml)
	framework -c 'config_files/citation/test_peerread_walk.yml'

experiment-citation-refseer:   # deepwalk on the refseer citation dataset (config_files/citation/test_refseer_walk.yml)
	framework -c 'config_files/citation/test_refseer_walk.yml'

# CHEMBL (leishmania)
experiment-chembl-leishmania-cola:         # coLaKG on chembl-leishmania (config_files/chembl/leishmania/test_chembl_cola.yml)
	framework -c 'config_files/chembl/leishmania/test_chembl_cola.yml'

experiment-chembl-leishmania-ephen:        # ePHEN on chembl-leishmania (config_files/chembl/leishmania/test_chembl_ephen.yml)
	framework -c 'config_files/chembl/leishmania/test_chembl_ephen.yml'

experiment-chembl-leishmania-gnn:          # GNN models on chembl-leishmania (config_files/chembl/leishmania/test_chembl_gnn.yml)
	framework -c 'config_files/chembl/leishmania/test_chembl_gnn.yml'

experiment-chembl-leishmania-translation:  # KGE translation models on chembl-leishmania (config_files/chembl/leishmania/test_chembl_translation.yml)
	framework -c 'config_files/chembl/leishmania/test_chembl_translation.yml'

experiment-chembl-leishmania-coconut-cola: # coLaKG on chembl-leishmania enriched with CoCoNut (config_files/chembl/leishmania/test_chembl_coconut_cola.yml)
	framework -c 'config_files/chembl/leishmania/test_chembl_coconut_cola.yml'

# CHEMBL (trypanosoma)
experiment-chembl-trypanosoma-ephen-berta:   # single ePHEN (ChemBERTa) run on chembl-trypanosoma, F-score (config_files/chembl/trypanosoma/test_chembl.yml)
	framework -c 'config_files/chembl/trypanosoma/test_chembl.yml'

experiment-chembl-trypanosoma-cola:          # coLaKG on chembl-trypanosoma (config_files/chembl/trypanosoma/test_chembl_cola.yml)
	framework -c 'config_files/chembl/trypanosoma/test_chembl_cola.yml'

experiment-chembl-trypanosoma-ephen-mi:      # ePHEN on chembl-trypanosoma with a mutual-information (mi) sweep 0.3/0.5/0.8 (config_files/chembl/trypanosoma/test_chembl_ephen.yml)
	framework -c 'config_files/chembl/trypanosoma/test_chembl_ephen.yml'

experiment-chembl-trypanosoma-gnn:           # GNN models on chembl-trypanosoma (config_files/chembl/trypanosoma/test_chembl_gnn.yml)
	framework -c 'config_files/chembl/trypanosoma/test_chembl_gnn.yml'

experiment-chembl-trypanosoma-translation:   # KGE translation models on chembl-trypanosoma (config_files/chembl/trypanosoma/test_chembl_translation.yml)
	framework -c 'config_files/chembl/trypanosoma/test_chembl_translation.yml'

experiment-chembl-trypanosoma-coconut-cola:         # coLaKG on chembl-trypanosoma enriched with CoCoNut (config_files/chembl/trypanosoma/test_chembl_coconut_cola.yml)
	framework -c 'config_files/chembl/trypanosoma/test_chembl_coconut_cola.yml'

experiment-chembl-trypanosoma-coconut-deep:         # deepwalk on chembl-trypanosoma enriched with CoCoNut (config_files/chembl/trypanosoma/test_chembl_coconut_deep.yml)
	framework -c 'config_files/chembl/trypanosoma/test_chembl_coconut_deep.yml'

experiment-chembl-trypanosoma-coconut-ephen:        # ePHEN on chembl-trypanosoma enriched with CoCoNut (config_files/chembl/trypanosoma/test_chembl_coconut_ephen.yml)
	framework -c 'config_files/chembl/trypanosoma/test_chembl_coconut_ephen.yml'

experiment-chembl-trypanosoma-coconut-gnn:          # GNN models on chembl-trypanosoma enriched with CoCoNut (config_files/chembl/trypanosoma/test_chembl_coconut_gnn.yml)
	framework -c 'config_files/chembl/trypanosoma/test_chembl_coconut_gnn.yml'

experiment-chembl-trypanosoma-coconut-translation:  # TransE on chembl-trypanosoma enriched with CoCoNut (config_files/chembl/trypanosoma/test_chembl_coconut_translation.yml)
	framework -c 'config_files/chembl/trypanosoma/test_chembl_coconut_translation.yml'

# ---------------------------------------------------------------------------
# Chart generation: build CD-Diagrams from the result CSVs in
# experiment_results/ with the chart_generation CLI. The -f list must only
# contain CSVs that share the chosen performance metric (e.g. MAP@5).
# ---------------------------------------------------------------------------

chart-map5:   # CD-Diagram of MAP@5 across the @5 datasets (plain + DBpedia-enriched)
	chart_generation -c 'cd-diagram' -p 'MAP@5' \
		-f "['ml-100k.csv', 'ml-1m.csv', 'lastfm.csv', 'douban-movie.csv', 'amazon-video_games-5.csv', 'ml-100k_enriched.csv', 'ml-1m_enriched.csv', 'lastfm_enriched.csv', 'douban-movie_enriched.csv']" \
		-i 'experiment_results' -o 'charts' -n 'MAP@5.pdf'

chart-ndcg5:  # CD-Diagram of nDCG@5 across the @5 datasets (plain + DBpedia-enriched)
	chart_generation -c 'cd-diagram' -p 'nDCG@5' \
		-f "['ml-100k.csv', 'ml-1m.csv', 'lastfm.csv', 'douban-movie.csv', 'amazon-video_games-5.csv', 'ml-100k_enriched.csv', 'ml-1m_enriched.csv', 'lastfm_enriched.csv', 'douban-movie_enriched.csv']" \
		-i 'experiment_results' -o 'charts' -n 'nDCG@5.pdf'

chart-map10:  # CD-Diagram of MAP@10 across the fixed DBpedia-2016-10 translation runs
	chart_generation -c 'cd-diagram' -p 'MAP@10' \
		-f "['fixed_db16_runs/ml-100k_newtrans.csv', 'fixed_db16_runs/ml-1m_newtrans.csv', 'fixed_db16_runs/lastfm_newtrans.csv', 'fixed_db16_runs/douban-movie_newtrans.csv']" \
		-i 'experiment_results' -o 'charts' -n 'MAP@10.pdf'

# ---------------------------------------------------------------------------
# Docs: regenerate the benchmark results page from the result CSVs.
# The generator is CWD-independent (it resolves paths from its own location),
# so this works from the repository root where the Makefile lives.
# ---------------------------------------------------------------------------
results:
	python3 src/generate_results.py

.PHONY: ml-100k ml-1m lastfm book-crossing steam douban-movie mind-small \
	chembl-trypanosoma chembl-leishmania yelp amazon-video_games-5 \
	acl arxiv peerread refseer \
	enrich_ml-100k enrich_ml-1m enrich_lastfm enrich_douban-movie \
	enrich_mind-small enrich_chembl-trypanosoma enrich_chembl-leishmania \
	experiment-ml-100k-deepwalk experiment-ml-100k-f-score \
	experiment-ml-100k experiment-ml-100k-enriched experiment-ml-1m \
	experiment-ml-1m-enriched experiment-lastfm experiment-lastfm-enriched \
	experiment-douban-movie experiment-douban-movie-enriched \
	experiment-douban-movie-gnns experiment-douban-movie-deepwalk \
	experiment-yelp experiment-yelp-deepwalk \
	experiment-amazon-video_games-5 experiment-amazon-video_games-5-transE \
	experiment-mind-small experiment-mind-small-gnns \
	experiment-mind-small-deepwalk experiment-gnns-lastfm experiment-coLaKG \
	experiment-gnn-bPRMF experiment-gnn-cFKG experiment-gnn-cKE \
	experiment-gnn-coLaKG experiment-gnn-entity2rec experiment-gnn-kGAT \
	experiment-kge-transE experiment-kge-transH experiment-kge-transR \
	experiment-kge-transD experiment-kge-tuckER experiment-kge-rESCAL \
	experiment-kge-distMult experiment-kge-complEx experiment-kge-rotatE \
	experiment-kge-ephen experiment-kge-ephen-graph \
	experiment-ablation-kge-1 experiment-ablation-kge-2 \
	experiment-ablation-kge-enriched-1 experiment-ablation-kge-enriched-2 \
	experiment-ablation-gnn-1 experiment-ablation-gnn-2 \
	experiment-citation-acl experiment-citation-arxiv \
	experiment-citation-peerread experiment-citation-refseer \
	experiment-chembl-leishmania-cola experiment-chembl-leishmania-ephen \
	experiment-chembl-leishmania-gnn experiment-chembl-leishmania-translation \
	experiment-chembl-leishmania-coconut-cola \
	experiment-chembl-trypanosoma-ephen-berta experiment-chembl-trypanosoma-ephen-mi \
	experiment-chembl-trypanosoma-cola experiment-chembl-trypanosoma-gnn \
	experiment-chembl-trypanosoma-translation \
	experiment-chembl-trypanosoma-coconut-cola \
	experiment-chembl-trypanosoma-coconut-deep \
	experiment-chembl-trypanosoma-coconut-ephen \
	experiment-chembl-trypanosoma-coconut-gnn \
	experiment-chembl-trypanosoma-coconut-translation \
	chart-map5 chart-ndcg5 chart-map10 results
