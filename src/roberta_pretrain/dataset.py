from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum

from datasets import Dataset, DatasetDict, concatenate_datasets
from datasets import load_dataset as hf_load_dataset
from transformers import AutoTokenizer


class SplitKey(StrEnum):
    train = "train"
    valid = "valid"
    test = "test"


def load_dataset(ds: str, split: SplitKey) -> Dataset:
    subset = "en" if ds == "malteos/tmp4b" else "eng_latn"
    return hf_load_dataset(ds, subset, split=split)


@dataclass(frozen=True)
class DatasetBuilder:
    datasets: Sequence[str]
    tokenizer_name: str
    dataset_dir: str
    max_length: int

    def run(self) -> None:
        dataset_li = []
        for ds in self.datasets:
            dataset_li.append(load_dataset(ds, SplitKey.train))

        dataset = concatenate_datasets(dataset_li)
        dataset = dataset.select_columns(["text"])
        dataset = dataset.shuffle(seed=1122)

        tokenizer = AutoTokenizer.from_pretrained(self.tokenizer_name)
        dataset = dataset.map(
            lambda x: tokenizer(x["text"], max_length=self.max_length, truncation=True)
        )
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
