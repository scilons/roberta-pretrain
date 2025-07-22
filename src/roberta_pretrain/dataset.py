from dataclasses import dataclass
from enum import StrEnum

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
        return f"{split}[{self._start}%:{self._end}%]"

    @classmethod
    def parse_args(cls, arg: str) -> "DatasetWithRange":
        # Example: dataset_name:10-90
        parts = arg.split(":")
        dataset_name = parts[0]
        _range = parts[1]
        range_parts = _range.split("-")
        _start = int(range_parts[0])
        _end = int(range_parts[1])
        return cls(dataset=dataset_name, _start=_start, _end=_end)


def load_dataset(dataset_with_range: DatasetWithRange) -> Dataset:
    return hf_load_dataset(
        dataset_with_range.dataset,
        split=dataset_with_range.to_hf_string(SplitKey.train),
        columns=["text"],
    )


@dataclass(frozen=True)
class DatasetBuilder:
    dataset_with_range: DatasetWithRange
    tokenizer_name: str
    dataset_dir: str
    max_length: int
    stride: int

    def run(self) -> None:
        dataset = load_dataset(self.dataset_with_range)
        dataset = dataset.select_columns(["text"])
        dataset = dataset.shuffle(seed=1122)

        tokenizer = AutoTokenizer.from_pretrained(self.tokenizer_name)

        # def tokenize_function(examples):
        #     return tokenizer(
        #         examples["text"],
        #         max_length=512,
        #         truncation=True,
        #         stride=128,
        #         return_overflowing_tokens=True,
        #         return_attention_mask=True,
        #         padding="max_length",
        #     )
        #
        # tokenized_dataset = dataset.map(
        #     tokenize_function,
        #     batched=True,
        #     remove_columns=["text"],
        # )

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
                )
            )
        else:
            # `max_length` is currently required, so this block should be not reached.
            dataset = dataset.map(lambda x: tokenizer(x["text"]), batched=True)

        dataset = dataset.remove_columns("text")

        train_testvalid = dataset.train_test_split(test_size=0.2)
        test_valid = train_testvalid["test"].train_test_split(test_size=0.5)

        datasets = DatasetDict(
            {
                SplitKey.train: train_testvalid["train"],
                SplitKey.valid: test_valid["train"],
                SplitKey.test: test_valid["test"],
            }
        )
        datasets.save_to_disk(self.dataset_dir)
