from dataclasses import dataclass
from enum import StrEnum
from typing import Union

from datasets import Dataset, DatasetDict
from datasets import load_dataset as hf_load_dataset
from transformers import AutoTokenizer


class SplitKey(StrEnum):
    train = "train"
    valid = "valid"
    test = "test"


@dataclass
class DatasetWithRange:
    dataset: str
    _start: int
    _end: int

    def __post_init__(self) -> None:
        assert self._start >= 0, (
            "`_start` must be larger than 0, " + f"but now it's {self._start}"
        )
        assert self._end <= 100, (
            "`_end` must be smaller than 0, " + f"but now it's {self._end}"
        )
        assert self._end >= self._start, (
            "`_end` must be larger than 0, "
            + f"but now it's start: {self._start}, end: {self._end}."
        )

    def to_hf_string(self, split: SplitKey) -> str:
        if split:
            return f"{split}[{self._start}%:{self._end}%]"
        else:
            return f"{SplitKey.train}+{SplitKey.test}+{SplitKey.valid}"

    @classmethod
    def parse_args(cls, arg: str) -> "DatasetWithRange":
        # Example: dataset_name:10-90
        parts = arg.split(":")
        if len(parts) == 2:
            dataset_name = parts[0]
            _range = parts[1]
            range_parts = _range.split("-")
            _start = int(range_parts[0])
            _end = int(range_parts[1])
        else:
            _start = 0
            _end = 100
            dataset_name = arg

        return cls(dataset=dataset_name, _start=_start, _end=_end)


def load_dataset(dataset: Union[DatasetWithRange, str], split=None) -> Dataset:
    dataset_name = None
    if type(dataset) is str:
        dataset_name = dataset
    elif isinstance(dataset, DatasetWithRange):
        dataset_name = dataset.dataset

    if split is None:
        return hf_load_dataset(
            dataset_name,
            split=split,
            streaming=True,
            columns=["text"],
        )
    else:
        return hf_load_dataset(
            dataset_name,
            split=dataset.to_hf_string(split),
            streaming=True,
            columns=["text"],
        )


@dataclass(frozen=True)
class DatasetBuilder:
    dataset_with_range: DatasetWithRange
    tokenizer_name: str
    dataset_dir: str
    max_length: int
    stride: int
    split: SplitKey = None
    num_workers: int = 4
    dataset_name: str = None

    def run(self) -> None:
        if self.dataset_name:
            dataset = load_dataset(self.dataset_name, split=self.split)
        else:
            dataset = load_dataset(self.dataset_with_range, split=self.split)
        dataset = dataset.select_columns(["text"])
        dataset = dataset.shuffle(seed=1122)

        tokenizer = AutoTokenizer.from_pretrained(self.tokenizer_name)

        if self.max_length:
            dataset = dataset.map(
                lambda x: tokenizer(
                    x["text"],
                    max_length=self.max_length,
                    truncation=True,
                    stride=self.stride,
                    return_overflowing_tokens=True,
                    return_attention_mask=True,
                    padding="max_length",
                ),
                batched=True,
                remove_columns=["text"],
                num_proc=self.num_workers
            )
        else:
            # `max_length` is currently required, so this block should be not reached.
            dataset = dataset.map(
                lambda x: tokenizer(x["text"]),
                batched=True,
                num_proc=self.num_workers,
                remove_columns=["text"]
            )

        # dataset = dataset.remove_columns("text")

        train_dataset = None
        test_dataset = None
        valid_dataset = None
        if isinstance(dataset, DatasetDict):
            if 'train' in dataset.keys():
                train_dataset = dataset['train']
            if 'test' in dataset.keys():
                test_dataset = dataset['test']
                test_valid = test_dataset.train_test_split(test_size=0.5)
                valid_dataset = test_valid["train"]
                test_dataset = test_valid["test"]

        else:
            # We assume a split was selected so we split that
            train_testvalid = dataset.train_test_split(test_size=0.2)
            train_dataset = train_testvalid["train"]
            test_valid = train_testvalid["test"].train_test_split(test_size=0.5)
            valid_dataset = test_valid["train"]
            test_dataset = test_valid["test"]

        datasets = DatasetDict(
            {
                SplitKey.train: train_dataset,
                SplitKey.valid: valid_dataset,
                SplitKey.test: test_dataset,
            }
        )
        datasets.save_to_disk(self.dataset_dir)
