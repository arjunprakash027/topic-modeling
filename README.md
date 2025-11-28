# Topic Modeling with BERTopic

This project provides a flexible and powerful topic modeling pipeline using the BERTopic library. It's designed to help you discover topics in your text data with ease, while also offering options for advanced configuration and optimization.

## Features

- **State-of-the-Art Topic Modeling:** Leverages BERTopic, which combines sentence embeddings with clustering to create dense and coherent topics.
- **Customizable Architecture:** You can easily swap out the core components of the BERTopic model, including:
    - **Dimensionality Reduction:** UMAP for reducing the dimensionality of embeddings.
    - **Clustering:** HDBSCAN for clustering the reduced embeddings.
    - **Vectorization:** CountVectorizer for creating the bag-of-words representation of topics.
- **Pre-computed Embeddings:** Save time on repeated runs by using pre-computed sentence embeddings.
- **Hyperparameter Optimization:** Automatically find the best hyperparameters for your topic model using Optuna.
- **Comprehensive Evaluation:** Evaluate the quality of your topics using a weighted combination of coherence and diversity scores.

## Installation

To get started, it's recommended to create a virtual environment. Then, you can install the required dependencies using the `requirements.txt` file:

```bash
pip install -r requirements.txt
```

## Usage

Here's a quick example of how to use the topic modeling pipeline:

```python
import pandas as pd
from topic_model.model import Topic_Model
from topic_model.utils import Config, Parameters, clean_text, replace_text_options

# 1. Load and Prepare Your Data
# The `map.yaml` file contains rules for text cleaning.
replacement_options = replace_text_options("map.yaml")
df = pd.read_csv("train_data.csv", delimiter=",")
df["mod"] = df["Tweet content"].str.lower().apply(clean_text, args=(replacement_options,))

# 2. Configure the Topic Model
# You can start with the default parameters or customize them.
params = Parameters(
    umap_params={"random_state": 42},
    hdbscan_params={"cluster_selection_method": "eom"}
)

config = Config(
    dataframe=df,
    text_column="mod",
    params=params,
    # To use pre-computed embeddings:
    # embedding_location="path/to/your/embeddings.pt"
)

# 3. Train the Model
tm = Topic_Model(config=config)
tm.fit()

# 4. Access the Results
# The trained BERTopic model
trained_model = tm.get_trained_model

# The DataFrame with assigned topics
clustered_df = tm.get_dataframe

print(clustered_df.head())
```

## Configuration

The pipeline is configured through two main dataclasses: `Parameters` and `Config`.

### `Parameters`

This class holds the parameters for the core components of the BERTopic model.

- `n_neighbors` (int): The number of neighbors for UMAP.
- `n_components` (int): The number of components for UMAP.
- `min_samples` (int): The minimum number of samples for HDBSCAN.
- `min_cluster_size` (int): The minimum cluster size for HDBSCAN.
- `min_topic_size` (int): The minimum size of a topic in BERTopic.
- `umap_params` (dict): A dictionary for any other UMAP parameters.
- `hdbscan_params` (dict): A dictionary for any other HDBSCAN parameters.
- `countvec_params` (dict): A dictionary for any other CountVectorizer parameters.

### `Config`

This class holds the overall configuration for the pipeline.

- `dataframe` (pd.DataFrame): The DataFrame containing your text data.
- `text_column` (str): The name of the column with the text to be modeled.
- `embedding_location` (str, optional): The file path to your pre-computed embeddings.
- `params` (Parameters): An instance of the `Parameters` class.
- `optimize` (bool): Set to `True` to enable hyperparameter optimization.
- `coherence_weight` (float): The weight for the coherence score during optimization.
- `diversity_weight` (float): The weight for the diversity score during optimization.
- `n_batch` (int): The number of batches to split the data into during optimization.
- `n_trials` (int): The number of optimization trials to run.
- `encoder` (str): The name of the SentenceTransformer model to use for encoding if `embedding_location` is not provided.

## Hyperparameter Optimization

If you set `optimize=True` in the `Config`, the pipeline will use Optuna to search for the best hyperparameters for your model. The optimization process aims to maximize a combined score of topic coherence and diversity.

## Evaluation

The quality of the topics is measured by a weighted combination of two metrics:

- **Coherence Score:** This measures how semantically similar the words within a topic are. It uses the `c_v` coherence measure from Gensim.
- **Diversity Score:** This is calculated based on the Jaccard similarity between the sets of words in different topics. A higher diversity score means the topics are more distinct.

The final evaluation score is calculated as:
`score = (coherence_score * coherence_weight) + (diversity_score * diversity_weight)`
