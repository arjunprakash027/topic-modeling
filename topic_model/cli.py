# cli.py
import click
import pandas as pd

from .model import Topic_Model
from .utils import Config, clean_text, replace_text_options


@click.command()
@click.option(
    "--dataset",
    required=True,
    help="Provide the Dataset location if available",
    type=str,
)
@click.option(
    "--embedding",
    default=None,
    help="Provide the embedding location if available",
    type=str,
)
@click.option(
    "--column",
    required=True,
    help="Provide the column name of text corpus on which modeling must be performed",
    type=str,
)
@click.option(
    "--optimize",
    is_flag=True,
    default=False,
    help="A flag to enable optimization (optimization might take a long time to run depending on hardware)",
)
@click.option("--delimiter", default=",", help="Delimiter used in the csv file", type=str)
@click.option("--save-output-csv", default=None, help="Name to save the output as csv")
@click.option("--save-output-model", default=None, help="Name to save BERTopic model to disk")
def run_model_cli(
    dataset, embedding, column, optimize, delimiter, save_output_csv, save_output_model
):
    replacement_options = replace_text_options("map.yaml")

    df = pd.read_csv(dataset, delimiter=delimiter)

    df["mod"] = df[column].str.lower().apply(clean_text, args=(replacement_options,))

    c = Config(dataframe=df, embedding_location=embedding, text_column="mod", optimize=optimize)

    tm = Topic_Model(config=c)

    tm.fit()

    if save_output_csv:
        tm.get_dataframe.to_csv(save_output_csv)
    if save_output_model:
        tm.best_topic_model.save(save_output_model)


if __name__ == "__main__":
    run_model_cli()
