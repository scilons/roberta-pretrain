from argparse import ArgumentParser
from dataclasses import dataclass

from roberta_pretrain.dataset import DatasetBuilder, DatasetWithRange


@dataclass(frozen=True)
class Config:
    dataset_with_range: DatasetWithRange
    tokenizer_name: str
    dataset_dir: str
    max_length: int | None


def parse_args() -> Config:
    parser = ArgumentParser()
    parser.add_argument(
        "--dataset-with-range",
        type=DatasetWithRange.parse_args,
        required=True,
        help="example: dataset_name:10-20."
        + "This will take from 10% to 20% of the dataset.",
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
        default=None,
        required=False,
        help="number of max length.",
    )
    args = parser.parse_args()

    return Config(
        dataset_with_range=args.dataset_with_range,
        tokenizer_name=args.tokenizer,
        dataset_dir=args.output_dir,
        max_length=args.max_length,
    )


def run(config: Config) -> None:
    builder = DatasetBuilder(
        dataset_with_range=config.dataset_with_range,
        tokenizer_name=config.tokenizer_name,
        dataset_dir=config.dataset_dir,
        max_length=config.max_length,
    )
    builder.run()


if __name__ == "__main__":
    config = parse_args()
    run(config)
