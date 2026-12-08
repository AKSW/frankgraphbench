from ..dataset import CitationDataset


class ACL(CitationDataset):
    """ACL transformation into FranK class"""
    def __init__(self, input_path, output_path, n_workers=1):
        super().__init__(input_path, output_path, n_workers)

        self.item_fields = {
            "item_id::string": "item_id",
            "title::string": "title",
            "abstract::string": "abstract",
            "authors::string_list": "authors",
        }
        # for now user mirrors items as both citing and cited papers are papers with paper data attached to them
        self.user_fields = {
            "user_id::string": "user_id",
            "title::string": "title",
            "abstract::string": "abstract",
            "authors::string_list": "authors",
        }
        # rating comes directly from contexts.json
        self.rating_fields = {
            "user_id::string": "citing_id",
            "item_id::string": "refid",
            "rating::number": "rating",
            "mask_context::string": "masked_text",
            "raw_context::string": "citation_context",
        }

    def entity_linking(self, df_item):
        super().entity_linking(df_item)

    def enrich(self, df_map):
        super().enrich(df_map)