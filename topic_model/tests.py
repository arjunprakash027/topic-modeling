# tests.py
import os

import pandas as pd
import pytest
from bertopic import BERTopic
from hypothesis import given
from hypothesis import strategies as st

from .model import Topic_Model, build_model
from .utils import Config, Parameters, Prepared_Dataset, clean_text, replace_text_options


@given(
    n_neighbors=st.integers(min_value=2, max_value=100),
    n_components=st.integers(min_value=2, max_value=50),
    min_samples=st.integers(min_value=1, max_value=20),
    min_cluster_size=st.integers(min_value=2, max_value=50),
    min_topic_size=st.integers(min_value=2, max_value=50),
)
def test_build_model(n_neighbors, n_components, min_samples, min_cluster_size, min_topic_size):
    # Create a Parameters object with the generated values
    params = Parameters(
        n_neighbors=n_neighbors,
        n_components=n_components,
        min_samples=min_samples,
        min_cluster_size=min_cluster_size,
        min_topic_size=min_topic_size,
    )

    # Call the function to build the model
    model = build_model(params)

    assert isinstance(model, BERTopic), "The model should be an instance of BERTopic"


@pytest.fixture(scope="session")
def test_config():
    test_csv_path = os.path.join(os.path.dirname(__file__), "test_data", "test.csv")
    test_em_path = os.path.join(os.path.dirname(__file__), "test_data", "embedding_test.csv.pt")

    params = Parameters(
        n_neighbors=2,
        n_components=2,
        min_samples=1,
        min_cluster_size=2,
        min_topic_size=2,
    )

    replacement_options = replace_text_options("map.yaml")

    df = pd.read_csv(test_csv_path, delimiter=",")

    df["mod"] = df["Tweet content"].str.lower().apply(clean_text, args=(replacement_options,))

    config = Config(
        dataframe=df,
        embedding_location=test_em_path,
        params=params,
        text_column="mod",
        optimize=False,
    )

    return config


@pytest.fixture(scope="session")
def topic_model(test_config) -> Topic_Model:
    tm = Topic_Model(config=test_config)
    tm.fit()
    return tm


def test_model_returns_dataframe(topic_model):
    df = topic_model.get_dataframe
    assert isinstance(df, pd.DataFrame), "The dataframe is not of type pandas dataframe"


def test_get_parameters(topic_model):
    params = topic_model.get_parameters
    assert isinstance(params, Parameters), "get_parameters is not of type Parameters"


def test_prepared_dataset(topic_model, test_config):
    prepared_data = topic_model.get_docs_and_embedding
    assert isinstance(
        prepared_data, Prepared_Dataset
    ), "Embeddings and docs is not of type Prepared_Dataset"
    assert len(prepared_data.docs) == len(
        prepared_data.df[test_config.text_column]
    ), "Docs is not the size of text column"
    assert len(prepared_data.embeddings) == len(
        prepared_data.docs
    ), "Embeddings length is not equal to docs length"


def test_trained_model(topic_model):
    trained_model = topic_model.get_trained_model
    assert isinstance(trained_model, BERTopic), "Trained model is not of type BERTopic"


def test_dataframe_columns(topic_model):
    df = topic_model.get_dataframe
    expected_columns = ["topics_number", "topic_probablity", "topic_representation"]
    for col in expected_columns:
        assert col in df.columns, f"Column '{col}' is not present in the DataFrame"
