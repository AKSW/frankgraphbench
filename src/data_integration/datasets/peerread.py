from ..dataset import Dataset


class PeerRead(Dataset):
    """PeerRead transformation into FranK class"""
    def __init__(self, input_path, output_path, n_workers=1):
        super().__init__(input_path, output_path, n_workers)
        
        # update to the correc fields
        
        # self.item_fields = [
        #     "item_id::string",
        #     "paperid::string",
        #     "title::string",
        #     "abstract::string",
        #     "authors::string",
        #     "venue::string",
        #     "venueType::string",
        #     "year::number",
        # ]
        # # for now user mirros items as both citing and cited papers are papers with paper data attached to them
        # self.user_fields = [
        #     "user_id::string",
        #     "paperid::string",
        #     "title::string",
        #     "abstract::string",
        #     "authors::string",
        #     "venue::string",
        #     "venueType::string",
        #     "year::number",
        # ]
        # # rating comes directly from contexts.json
        # self.rating_fields = [
        #     "user_id::string",
        #     "item_id::string",
        #     "raw_context::string",
        #     "mask_context::string",
        # ]

    def load_item_data(self):
        super().load_item_data()

    def load_user_data(self):
        super().load_user_data()

    def load_rating_data(self):
        super().load_rating_data()

    def entity_linking(self, df_item):
        super().entity_linking(df_item)

    def enrich(self, df_map):
        super().enrich(df_map)