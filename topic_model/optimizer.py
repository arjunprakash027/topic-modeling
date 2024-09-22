from typing import Dict, List

import numpy as np
import optuna
from gensim.corpora import Dictionary
from tqdm import tqdm

# internal
from .utils import Parameters, Evaluator


class HyperparameterOptimiser:
    """Class for hyperparameter optimisation using optuna

    Optuna samples parameters in an intelligent way and assesses which
    parameter combinations perform best

    Contains:
    - __init__ which sets up the optimisation
    - __call__ which is run for each trial
    - objective which is the function to optimise, & calls evaluate_model()
    - get_params which defines the distributions to sample parameters from
    """

    def __init__(
        self,
        docs: List[str],
        embedding: np.ndarray,
        coherence_weight: float,
        diversity_weight: float,
    ) -> None:
        self.docs = docs
        self.embedding = embedding
        self.tokenized_docs = [doc.split() for doc in docs]
        self.dictionary = Dictionary(self.tokenized_docs)
        self.coherence_weight = coherence_weight
        self.diversity_weight = diversity_weight

    def __call__(self, trial: Dict):
        params = self.get_params(trial)
        score = self.objective(params)

        return score

    def objective(self, params: Parameters) -> float:
        """
        The function that optuna tries to maximize
        Returns:
            float: 0.5
        """
        try:
            from .model import build_model

            topic_model = build_model(params=params)
            topics, probs = topic_model.fit_transform(self.docs, self.embedding)
            return Evaluator.evaluate_model(
                topic_model,
                self.tokenized_docs,
                self.dictionary,
                coherence_weighting=self.coherence_weight,
                diversity_weighting=self.diversity_weight,
            )

        except Exception as e:
            print(e)
            return -1.0

    def get_params(self, trial) -> Dict:
        """
        Constructs the trial dictionary for optimization
        Takes trial object from optuna as input
        Returns:
            dict
        """
        return Parameters(
            n_neighbors=trial.suggest_int("n_neighbors", 4, 75),
            n_components=trial.suggest_int("n_components", 2, 6),
            min_samples=trial.suggest_int("min_samples", 10, 200),
            min_cluster_size=trial.suggest_int("min_cluster_size", 25, 250),
            min_topic_size=trial.suggest_int("min_topic_size", 10, 75),
        )


def run_optimisation(
    docs: List[str],
    embedding: np.ndarray,
    coherence_weight: float,
    diversity_weight: float,
    n_batches: int,
    n_trials: int,
) -> Parameters:
    """Run optimisation in batches of 10 trials.

    Each trial samples new parameters and checks model performance.

    Args:
        docs (List[str]): List of documents.
        embedding (np.ndarray): Embedding matrix.
        coherence_weight (float): Weight for coherence.
        diversity_weight (float): Weight for diversity.
        n_batches (int): Number of batches.
        n_trials (int): Number of trials per batch.

    Returns:
        Parameters: Best hyperparameters found.
    """

    try:
        my_objective = HyperparameterOptimiser(docs, embedding, coherence_weight, diversity_weight)

        sampler = optuna.samplers.TPESampler(seed=0)

        study = optuna.create_study(sampler=sampler, direction="maximize")

        for _ in tqdm(range(n_batches)):
            study.optimize(my_objective, n_trials=n_trials)

        best_params_raw = study.best_trial.params
        best_params = Parameters(
            n_components=best_params_raw["n_components"],
            n_neighbors=best_params_raw["n_neighbors"],
            min_cluster_size=best_params_raw["min_cluster_size"],
            min_samples=best_params_raw["min_samples"],
            min_topic_size=best_params_raw["min_topic_size"],
        )

        return study, best_params

    except Exception as e:
        print(f"Error while optimizing the code : {e}")
        raise
