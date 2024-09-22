import os
from dataclasses import dataclass, field
from itertools import combinations
from typing import Dict, List

import numpy as np
import pandas as pd
import yaml
from bertopic import BERTopic
from gensim.corpora import Dictionary
from gensim.models.coherencemodel import CoherenceModel


@dataclass
class Parameters:
    n_neighbors: int = field(default=20)
    n_components: int = field(default=5)
    min_samples: int = field(default=20)
    min_cluster_size: int = field(default=143)
    min_topic_size: int = field(default=16)
    umap_params: Dict = field(default_factory=dict)
    hdbscan_params: Dict = field(default_factory=dict)
    countvec_params: Dict = field(default_factory=dict)


@dataclass
class Prepared_Dataset:
    docs: List
    embeddings: np.array
    df: pd.DataFrame


@dataclass
class Config:
    dataframe: pd.DataFrame
    text_column: str
    embedding_location: str = None
    params: Parameters = field(default_factory=Parameters)
    optimize: bool = False
    coherence_weight: int = 0.2
    diversity_weight: int = 0.8
    n_batch: int = 1
    n_trials: int = 10
    encoder: str = "sentence-transformers/all-MiniLM-L6-v2"


class Evaluator:
    """
    Class written for the purpose of evaluation.
    Curruntly has 2 Evaluators
    """

    @staticmethod
    def _calculate_jaccard_similarity(topics_words: List[List[str]]) -> float:
        """Calculate jaccard similarities between 2 topic word list at once and iterate across all combinations of topic word lists and find the mean value.
        Jaccard similarity is an simple similarity score between 2 sets calculated by "intersection (set A, set b)/union(set A, set b)".
        Value ranges between 0 to 1

            Args:
                topic_words (List[List[str]]): [[a,b,c],[b,d,e],[o,r,b]]

            Returns:
                float: 0.5
        """

        jaccard_similarities = []
        for topic_a, topic_b in combinations(topics_words, 2):
            intersection = set(topic_a).intersection(set(topic_b))
            union = set(topic_a).union(set(topic_b))
            jaccard_similarities.append(len(intersection) / len(union))
        return np.mean(jaccard_similarities)

    @staticmethod
    def _calculate_coherence_score(
        topic_words: List[List[str]],
        tokenized_docs: List[List[str]],
        dictionary: Dictionary,
    ) -> float:
        """Measures how well the words inside a particular topic relate to each other.

        Args:
            topic_words (List[List[str]]): List of topics, each topic is a list of words.
            tokenized_docs (List[List[str]]): List of tokenized documents.
            dictionary (Dictionary): Gensim dictionary that assigns IDs to documents.

        Returns:
            float: Coherence score.
        """

        cm = CoherenceModel(
            topics=topic_words,
            texts=tokenized_docs,
            dictionary=dictionary,
            coherence="c_v",
        )  # c_v models co-occurrence of each word set and finds similarity score using cosine similarity
        coherence_score = cm.get_coherence()
        return coherence_score

    @staticmethod
    def evaluate_model(
        topic_model: BERTopic,
        tokenized_docs: List[List[str]],
        dictionary: Dictionary,
        coherence_weight: float,
        diversity_weight: float,
    ) -> float:
        """Combines both jaccard and coherence score with particular weight for each score.

        Args:
            topic_model (BERTopic): The topic model to evaluate.
            tokenized_docs (List[List[str]]): List of tokenized documents.
            dictionary (Dictionary): Gensim dictionary that assigns IDs to documents.
            coherence_weight (float): Weight for the coherence score.
            diversity_weight (float): Weight for the diversity score.

        Returns:
            float: Combined score based on coherence and diversity weights.
        """

        topics = topic_model.get_topics()
        topic_words = []
        for topic_id, terms in topics.items():
            words = [term for term, _ in terms]
            if words:
                topic_words.append(words)
            if not topic_words:
                return -1.0

        coherence_score = Evaluator._calculate_coherence_score(
            topic_words, tokenized_docs, dictionary
        )
        diversity_score = 1 - Evaluator._calculate_jaccard_similarity(topic_words)
        # Combine scores
        combined_score = coherence_score * coherence_weight + diversity_score * diversity_weight
        return combined_score


def replace_text_options(file_path: str) -> Dict:
    with open(file_path, "r") as file:
        config = yaml.safe_load(file)
    return config["replacements"]


def clean_text(text: str, replacement_option: Dict[str, str]) -> str:
    """
    Utility function to clean the transcription text as a pandas Series
    Returns:
        pd.Series
    """
    if not pd.isna(text):
        for key, value in replacement_option.items():
            text = text.replace(key, value)
        return text

    else:
        raise Exception("The provided text is not a string or is empty")
