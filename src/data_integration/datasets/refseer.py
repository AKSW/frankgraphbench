import json
import os
import re
import unicodedata

import pandas as pd

from ..dataset import Dataset


class RefSeer(Dataset):
    """RefSeer transformation into FranK class"""
    def __init__(self, input_path, output_path, n_workers=1):
        super().__init__(input_path, output_path, n_workers)
        self.item_fields = {
            "item_id::string": "item_id",
            "paper_id::string": "paperid",
            "title::string": "title",
            "abstract::string": "abstract",
            "venue::string": "venue",
            "venue_type::string": "venueType",
            "year::number": "year",
            "authors::string_list": "authors",
        }
        # for now user mirros items as both citing and cited papers are papers with paper data attached to them
        self.user_fields = {
            "user_id::string": "user_id",
            "paper_id::string": "paperid",
            "title::string": "title",
            "abstract::string": "abstract",
            "venue::string": "venue",
            "venue_type::string": "venueType",
            "year::number": "year",
            "authors::string_list": "authors",
        }
        # rating comes directly from contexts.json
        self.rating_fields = {
            "user_id::string": "citing_id",
            "item_id::string": "refid",
            "rating::number": "rating",
            "mask_context::string": "masked_text",
            "raw_context::string": "raw",
        }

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

    def entity_linking(self, df_item):
        super().entity_linking(df_item)

    def enrich(self, df_map):
        super().enrich(df_map)