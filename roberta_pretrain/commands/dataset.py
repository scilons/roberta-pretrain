from argparse import ArgumentParser
from dataclasses import dataclass
from multiprocessing import cpu_count

from roberta_pretrain.dataset import DatasetBuilder, DatasetWithRange, SplitKey


@dataclass(frozen=True)
class Config:
    dataset_with_range: DatasetWithRange
    tokenizer_name: str
    dataset_dir: str
    max_length: int
    stride: int
    dataset: str = None  # This will be set to dataset_with_range.dataset if not provided
    split: SplitKey = None
    num_workers: int = cpu_count()


def parse_args() -> Config:
    parser = ArgumentParser()
    parser.add_argument(
        "--dataset-with-range",
        type=DatasetWithRange.parse_args,
        required=True,
        help="can be both a dataset name or with ranges. "
             "example: dataset_name:10-20."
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
        required=True,
        help="number of max length.",
    )
    parser.add_argument(
        "--split",
        type=str,
        required=False,
        default=None,
        help="Split of the dataset to process.",
    )
    parser.add_argument(
        "--stride",
        type=int,
        default=0,
        required=False,
        help="Stride size for sliding window tokenizer. "
        " Set zero or keep it unspecified not to do sliding window.",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=cpu_count(),
        required=False,
        help="Number of workers to use for tokenization.",
    )

    args = parser.parse_args()

    return Config(
        dataset_with_range=args.dataset_with_range,
        dataset=args.dataset,
        tokenizer_name=args.tokenizer,
        dataset_dir=args.output_dir,
        max_length=args.max_length,
        stride=args.stride,
        split=args.split,
        num_workers=args.num_workers
    )


def run(config: Config) -> None:
    builder = DatasetBuilder(
        dataset_with_range=config.dataset_with_range,
        tokenizer_name=config.tokenizer_name,
        dataset_dir=config.dataset_dir,
        max_length=config.max_length,
        stride=config.stride,
        split=config.split,
        num_workers=config.num_workers,
        dataset_name=config.dataset
    )
    builder.run()


if __name__ == "__main__":
    config = parse_args()
    run(config)
