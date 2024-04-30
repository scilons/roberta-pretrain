from argparse import ArgumentParser
from collections.abc import Sequence
from dataclasses import dataclass

from roberta_pretrain.dataset import DatasetBuilder


@dataclass(frozen=True)
class Config:
    datasets: Sequence[str]
    tokenizer_name: str
    dataset_dir: str
    max_length: int


def parse_args() -> Config:
    parser = ArgumentParser()
    parser.add_argument(
        "--datasets",
        nargs="+",
        type=str,
        required=True,
    )
    parser.add_argument(
        "--tokenizer",
        type=str,
        required=True,
        help="a tokenizer name or a path to a tokenizer",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        required=True,
        help="a directory path to a tokenized dataset",
    )
    parser.add_argument(
        "--max-length",
        type=int,
        required=True,
        help="number of max length.",
    )
    args = parser.parse_args()

    return Config(
        datasets=args.datasets,
        tokenizer_name=args.tokenizer,
        dataset_dir=args.output_dir,
        max_length=args.max_length,
    )


def run(config: Config) -> None:
    builder = DatasetBuilder(
        datasets=config.datasets,
        tokenizer_name=config.tokenizer_name,
        dataset_dir=config.dataset_dir,
        max_length=config.max_length,
    )
    builder.run()


if __name__ == "__main__":
    config = parse_args()
    run(config)
