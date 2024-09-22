import pandas as pd

from topic_model.model import Topic_Model
from topic_model.utils import Config, Parameters, clean_text, replace_text_options

if __name__ == "__main__":
    replacement_options = replace_text_options("map.yaml")

    df = pd.read_csv("train_data.csv", delimiter=",")

    df["mod"] = df["Tweet content"].str.lower().apply(clean_text, args=(replacement_options,))

    umap_props = {"random_state": 23}
    hdbscan_props = {"cluster_selection_method": "eom"}
    countvec_props = {"max_df": 0.95}

    prop = Parameters(
        umap_params=umap_props, hdbscan_params=hdbscan_props, countvec_params=countvec_props
    )

    c = Config(
        dataframe=df,
        embedding_location=r"embedding.pt",
        text_column="mod",
        optimize=False,
        params=prop,
    )

    tm = Topic_Model(config=c)

    tm.fit()
