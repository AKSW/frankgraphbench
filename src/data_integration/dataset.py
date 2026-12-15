import json
import os
import queue
import re
import string
import unicodedata
from string import Template

# import time
import pandas as pd
from SPARQLWrapper import JSON, SPARQLWrapper
from tqdm import tqdm

from .datasets.worker import Worker

MAX_RETRIES = 5


class EndpointQueryError(Exception):
    """Raised when a query to the SPARQL endpoint fails after all retries.

    Propagated by the retrying ``_query`` helper so that an irrecoverable
    endpoint failure can be surfaced instead of being silently swallowed.
    """


class Dataset:
    def __init__(self, input_path, output_path, n_workers=1,
                sparql_endpoint="http://141.57.8.18:8896/sparql"):
        r"""
        Base class for Recommender System's datasets
        """
        self.string_list_separator = "::"  # separator for string_list fields
        
        self.input_path = input_path
        self.output_path = output_path
        self.n_workers = n_workers

        self.sparql_endpoint = sparql_endpoint
        self.timeout = 1000
        self.max_retries = MAX_RETRIES

        # Output files
        self.item_filename = os.path.join(self.output_path, "item.csv")
        self.user_filename = os.path.join(self.output_path, "user.csv")
        self.rating_filename = os.path.join(self.output_path, "rating.csv")
        self.social_filename = os.path.join(self.output_path, "social.csv")
        self.map_filename = os.path.join(self.output_path, "map.csv")
        self.enriched_filename = os.path.join(self.output_path, "enriched.csv")

        # create output path if doesn't exist
        self.has_output_path()
        # Mapping regex special chars
        self._special_chars_map = str.maketrans({x: "" for x in string.punctuation})

        # The following variables need to be overwritten by the subclasses of Dataset()
        self.dataset_name = ""
        self.item_separator = ""
        self.user_separator = ""
        self.rating_separator = ""
        self.social_separator = ""
        # Chosen fields to be extracted from dataset and mapping between the original column name and
        # their standardized name
        # Example: {"movie_title": "movie_title::string"}
        self.reverse_dict = lambda x: {v: k for k, v in x.items()}
        self.item_fields = {}
        self.user_fields = {}
        self.rating_fields = {}
        self.map_query_template = Template(None)
        self.enrich_query_template = Template(None)

    def has_output_path(self):
        if not os.path.isdir(self.output_path):
            os.mkdir(self.output_path)

    def load_item_data(self) -> pd.DataFrame:
        """
        Loads item info of Dataset
        :return: returns pd.Dataframe containing each item info.
        """
        raise NotImplementedError

    def load_user_data(self) -> pd.DataFrame:
        """
        Loads user info of Dataset
        :return: returns pd.Dataframe containing each user info.
        """
        raise NotImplementedError

    def load_rating_data(self) -> pd.DataFrame:
        """
        Loads rating interactions of Dataset
        :return: returns pd.Dataframe containing each rating interaction.
        """
        raise NotImplementedError

    def load_social_data(self) -> pd.DataFrame:
        """
        Loads social links of Dataset
        :return: returns pd.Dataframe containing each social link between users.
        """
        raise NotImplementedError

    def entity_linking(self, df_item) -> pd.DataFrame:
        """
        Entity link each item to their corresponding DBpedia's URI
        :return: returns pd.Dataframe containing each item_id and their mapped URI
        """
        raise NotImplementedError

    def enrich(self, df_map):
        raise NotImplementedError

    def get_map_query(self, *args, **kwargs) -> str:
        """
        Returns query parameters to be substituted in the map query template.
        :returns: returns string query
        """
        raise NotImplementedError

    def get_enrich_query(self, *args, **kwargs) -> str:
        """
        Returns query parameters to be substituted in the enrich query template.
        :returns: returns string query
        """
        raise NotImplementedError

    def parallel_queries(self, queue, return_type=JSON):
        """
        Parallel query SPARQL endpoint using Threads
        :arguments:
            queue: queue of tuples indicating the item_id and SPARQL query string
        :returns: list containing tuples with item_id and response result in JSON
        """
        n_iters = queue.qsize()
        pbar = tqdm(total=n_iters)
        pbar.set_description("Requesting SPARQL endpoint for each item")

        # instantiating each Worker
        workers = []
        for _ in range(self.n_workers):
            worker = Worker(queue, lambda q: self._query(q, return_type), pbar)
            worker.start()
            workers.append(worker)

        for worker in workers:
            worker.join()
        pbar.close()

        # combining results
        responses = []
        for worker in workers:
            responses.extend(worker.local_results)

        return responses

    def sequential_queries(self, q, return_type=JSON):
        """
        Sequential query SPARQL endpoint
        :arguments:
            queue: queue of tuples indicating the item_id and SPARQL query string
        :returns: list containing tuples with item_id and response result in JSON
        """
        pbar = tqdm(total=q.qsize())
        pbar.set_description("Requesting SPARQL endpoint for each item")
        responses = []

        while True:
            try:
                idx, query = q.get(block=False)
                response = self._query(query, return_type)
                responses.append((idx, response))
                pbar.update(n=1)
                # time.sleep(2)
            except queue.Empty:
                break
            except Exception as e:  # noqa: BLE001
                print(f"Exception: {e}")

        return responses

    def _query(self, query, return_type=JSON) -> dict:
        """
        Query the SPARQL endpoint, retrying on any transient failure.

        Retries up to ``self.max_retries`` times. If every attempt fails, the
        last exception is raised as an ``EndpointQueryError``.
        """
        last_exception = None
        for attempt in range(1, self.max_retries + 1):
           try:
               sparql = SPARQLWrapper(self.sparql_endpoint)
               sparql.setTimeout(self.timeout)
               sparql.setQuery(query)
               sparql.setReturnFormat(return_type)
               return sparql.query().convert()
           except Exception as e:  # noqa: BLE001
               last_exception = e
               print(f"Query attempt {attempt}/{self.max_retries} failed: {e}")

        raise EndpointQueryError(
           f"Query failed after {self.max_retries} attempts: {last_exception}"
        ) from last_exception

    def convert_item_data(self):
        """
        Converts loaded item data to a processed csv (item.csv).
        """
        try:
            print(f"Creating file: {self.item_filename}.")
            df_item = self.load_item_data()
            print(f"{df_item.shape[0]} items with {df_item.shape[1]} Fields")
            print("Fields: " + ", ".join(df_item.columns))
            df_item.to_csv(self.item_filename, index=False)
        except NotImplementedError:
            print("Override load_item_data() method of your Dataset subclass.")

    def convert_user_data(self):
        """
        Converts loaded user data to a processed csv (user.csv).
        """
        try:
            print(f"Creating file: {self.user_filename}")
            df_user = self.load_user_data()
            print(f"{df_user.shape[0]} users with {df_user.shape[1]} Fields")
            print("Fields: " + ", ".join(df_user.columns))
            df_user.to_csv(self.user_filename, index=False)
        except NotImplementedError:
            print("Override load_user_data() of your Dataset subclass.")

    def convert_rating_data(self):
        """
        Converts loaded rating data to a processed csv (rating.csv)
        """
        try:
            print(f"Creating file: {self.rating_filename}")
            df_rating = self.load_rating_data()
            print(f"{df_rating.shape[0]} ratings with {df_rating.shape[1]} Fields")
            print("Fields: " + ", ".join(df_rating.columns))
            df_rating.to_csv(self.rating_filename, index=False)
        except NotImplementedError:
            print("Override load_rating_data() of your Dataset subclass.")

    def convert_social_data(self):
        """
        Converts loaded social data to a processed csv (social.csv)
        """
        try:
            print(f"Creating file: {self.social_filename}")
            df_social = self.load_social_data()
            print(f"{df_social.shape[0]} social link between users")
            df_social.to_csv(self.social_filename, index=False)
        except NotImplementedError:
            print("Override load_rating_data() of your Dataset subclass.")

    def map_URIs(self):
        """
        Maps each item to their corresponding DBpedia's URI.
        """
        try:
            df_item = pd.read_csv(self.item_filename)
            df_item.columns = [col.split("::")[0] for col in df_item.columns]
            print(f"Mapping each dataset item with DBpedia: {self.map_filename}")
            df_map = self.entity_linking(df_item)
            df_map.to_csv(self.map_filename, index=False)

            # print mapping statistics
            n_items = df_map.shape[0]
            n_unmatched = df_map[self.map_fields["URI"]].isna().sum()
            print(
                f"{n_unmatched} items weren't matched, corresponding to {n_unmatched/n_items*100:.2f}% of a total of {n_items}."
            )

        except NotImplementedError:
            print("Override entity_linking() method of your Dataset subclass.")

    def enrich_data(self):
        """
        Enrich each mapped item using DBpedia's resources.
        """

        try:
            df_map = pd.read_csv(self.map_filename)
            print(
                f"Enriching each item with DBpedia resources: {self.enriched_filename}"
            )
            df_enrich = self.enrich(df_map)
            df_enrich.to_csv(self.enriched_filename)

            self.report_enriching(df_enrich)

        except NotImplementedError:
            print("Override enrich() method of your Dataset subclass.")

    def report_enriching(self, df):
        n_rows = df.shape[0]
        for col in df.columns:
            n_rows_with = df[col].notna().sum()
            print(
                f"number of entities with the property {col}: {n_rows_with} ({n_rows_with/n_rows*100:.2f}%)"
            )


class CitationDataset(Dataset):
    """Base class for citation datasets (papers + citation contexts).

    Centralises the loading logic shared by the citation datasets
    (refseer, acl, arxiv, peerread) together with the ``_fix_special_chars``
    text-cleaning helper, so concrete datasets only need to declare their
    item/user/rating field mappings.
    """

    def _fix_special_chars(self, text):
        if not isinstance(text, str):
            return text

        # Remove Unicode replacement characters
        text = text.replace('\ufffd', '')

        # Remove common encoding artifacts
        text = re.sub(r'[�¤]', '', text)

        # Normalize Unicode characters
        text = unicodedata.normalize('NFKC', text)

        # Remove unwanted control characters
        text = ''.join(
            char for char in text
            if unicodedata.category(char)[0] != 'C'
            or char in '\n\r\t'
        )

        # Clean up multiple spaces
        text = re.sub(r'\s+', ' ', text).strip()

        return text

    def load_item_data(self) -> pd.DataFrame:
        filename = os.path.join(self.input_path, "papers.json")
        with open(filename, "r") as f:
            papers = json.load(f)
        
        data = {item: [] for item in self.item_fields}
        for paper in papers:
            data["item_id::string"].append(paper)
            data["authors::string_list"].append(self.string_list_separator.join(papers[paper].get("authors", [])))
            for field in list(self.item_fields.keys())[1:-1]:  # Exclude item_id and authors fields
                data[field].append(papers[paper].get(self.item_fields[field], ""))

        return pd.DataFrame(data)

    def load_user_data(self) -> pd.DataFrame:
        filename = os.path.join(self.input_path, "papers.json")
        with open(filename, "r") as f:
            papers = json.load(f)
        
        data = {item: [] for item in self.user_fields}
        for paper in papers:
            data["user_id::string"].append(paper)
            data["authors::string_list"].append(self.string_list_separator.join(papers[paper].get("authors", [])))
            for field in list(self.user_fields.keys())[1:-1]:  # Exclude user_id and authors fields
                data[field].append(papers[paper].get(self.user_fields[field], ""))

        return pd.DataFrame(data)

    def load_rating_data(self):
        filename = os.path.join(self.input_path, "contexts.json")
        with open(filename, "r") as f:
            contexts = json.load(f)

        data = {item: [] for item in self.rating_fields}
        for context in contexts:
            for field in self.rating_fields:
                if "rating" in field:
                    data[field].append(1)
                    continue
                data[field].append(self._fix_special_chars(contexts[context].get(self.rating_fields[field], "")))

        return pd.DataFrame(data)
