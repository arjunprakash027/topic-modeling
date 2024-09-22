# model.py
from typing import Dict

import pandas as pd
import torch
from bertopic import BERTopic
from hdbscan import HDBSCAN
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import CountVectorizer
from umap import UMAP

from .exeptions import TranscriptionNotFound
from .optimizer import run_optimisation

# internal
from .utils import Config, Parameters, Prepared_Dataset


def build_model(params: Parameters) -> BERTopic:
    """
    Utility function to build the model given parameters
    Optional parameters to include more parameters for umap, hdbscan and countVectorizer

    """

    umap_model = UMAP(
        n_neighbors=params.n_neighbors,
        n_components=params.n_components,
        metric="cosine",
        **params.umap_params,
    )

    hdbscan_model = HDBSCAN(
        min_samples=params.min_samples,
        min_cluster_size=params.min_cluster_size,
        **params.hdbscan_params,
    )

    vectorizer_model = CountVectorizer(
        stop_words="english", ngram_range=(1, 2), **params.countvec_params
    )

    print("\nModel Built")
    return BERTopic(
        umap_model=umap_model,
        hdbscan_model=hdbscan_model,
        vectorizer_model=vectorizer_model,
        min_topic_size=params.min_topic_size,
    )


class Topic_Model:
    def __init__(self, config: Config) -> None:
        if isinstance(config, Config):
            self.df = config.dataframe
            self.embedding_location = config.embedding_location
            self.text_column = config.text_column
            self.params = config.params
            self.optimize = config.optimize
            self.coherence_weight = config.coherence_weight
            self.diversity_weight = config.diversity_weight
            self.n_batch = config.n_batch
            self.n_trials = config.n_trials
            self.encoder = config.encoder

        else:
            raise Exception("The provided input is not of type Config")

    def _prepare_dataset(self) -> Prepared_Dataset:
        df = self.df

        try:
            docs = df[self.text_column].to_list()
            print("Tokenized docs generated done")

        except Exception as e:
            raise TranscriptionNotFound(e)

        try:
            if not self.embedding_location:
                model = SentenceTransformer(self.encoder)
                print(f"Embedding the text data using {self.encoder}")
                embedding_text = model.encode(docs, convert_to_tensor=True, show_progress_bar=True)
                print("Embedding done")
                torch.save(embedding_text.cpu(), f"embedding_{self.text_column}.pt")
            else:
                embedding_text = torch.load(self.embedding_location)
        except Exception as e:
            raise Exception(f"Error while embedding data : {e}")

        print("Embedding retreived")
        return Prepared_Dataset(docs=docs, embeddings=embedding_text.cpu().numpy(), df=df)

    @property
    def get_trained_model(self) -> BERTopic:
        try:
            return self.best_topic_model
        except Exception as e:
            raise Exception("Train the model before accessing best model")

    @property
    def get_parameters(self) -> Parameters:
        return self.params

    @property
    def get_dataframe(self) -> pd.DataFrame:
        if isinstance(self.df, Prepared_Dataset):
            return self.df.df

        return self.df

    @property
    def get_docs_and_embedding(self) -> Prepared_Dataset:
        try:
            return self.df
        except Exception as e:
            Exception(f"Error while retreiving embeddings {e}")

    def fit(self) -> None:
        self.df = self._prepare_dataset()

        if self.optimize:
            study, best_params = run_optimisation(
                docs=self.df.docs,
                embedding=self.df.embeddings,
                coherence_weight=self.coherence_weight,
                diversity_weight=self.diversity_weight,
                n_batches=self.n_batch,
                n_trials=self.n_trials,
            )
        else:
            best_params = self.params

        topic_model = build_model(best_params)

        print("Training Started")
        topics, probs = topic_model.fit_transform(self.df.docs, self.df.embeddings)
        print("Training Done")
        self.best_topic_model = topic_model
        self.params = best_params
        self.df.df["topics_number"] = topics
        self.df.df["topic_probablity"] = probs
        rep_df = topic_model.get_topic_info()
        self.df.df["topic_representation"] = self.df.df["topics_number"].apply(
            lambda topic: rep_df[rep_df["Topic"] == topic]["Representation"].tolist()[0]
        )
