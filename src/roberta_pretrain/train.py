import json
from collections.abc import Mapping
from dataclasses import dataclass
from logging import Logger
from typing import TYPE_CHECKING, Any

from datasets import concatenate_datasets, load_from_disk
from transformers import (
    AutoTokenizer,
    DataCollatorForLanguageModeling,
    Phi3Config,
    Phi3ForCausalLM,
    RobertaConfig,
    RobertaForMaskedLM,
    Trainer,
    TrainingArguments,
    set_seed,
)

from roberta_pretrain.custom_data_collator import (
    TokenLimitedDataCollatorForLanguageModeling,
)
from roberta_pretrain.dataset import SplitKey

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerFast


@dataclass(frozen=True)
class RobertaTrainer:
    seed: int
    dataset_dirs: list[str]
    tokenizer_name: str
    model_params: Mapping[str, Any]
    training_params: Mapping[str, Any]
    model_dir: str
    checkpoint_dir: str
    masking_prob: float
    metrics_file: str
    resume: bool
    logger: Logger
    report_to: str = "none"

    def run(self) -> None:
        set_seed(self.seed)

        datasets = [load_from_disk(_dir) for _dir in self.dataset_dirs]
        train_dataset = concatenate_datasets([d[SplitKey.train] for d in datasets])
        eval_dataset = concatenate_datasets([d[SplitKey.valid] for d in datasets])
        test_dataset = concatenate_datasets([d[SplitKey.test] for d in datasets])

        tokenizer: PreTrainedTokenizerFast = AutoTokenizer.from_pretrained(
            self.tokenizer_name
        )

        model_config = RobertaConfig(
            vocab_size=tokenizer.vocab_size, **self.model_params
        )
        model = RobertaForMaskedLM(model_config)

        # NOTE: We might want to use `DataCollatorForWholeWordMask`.
        # https://huggingface.co/docs/transformers/main_classes/data_collator#transformers.DataCollatorForWholeWordMask
        # data_collator = DataCollatorForLanguageModeling(
        #     tokenizer=tokenizer, mlm=True, mlm_probability=self.masking_prob
        # )
        data_collator = TokenLimitedDataCollatorForLanguageModeling(
            tokenizer=tokenizer,
            mlm=True,
            mlm_probability=self.masking_prob,
            max_length=512,
        )

        training_args = TrainingArguments(
            seed=self.seed,
            output_dir=self.checkpoint_dir,
            save_safetensors=False,
            report_to=self.report_to,
            **self.training_params,
        )
        trainer = Trainer(
            model=model,
            args=training_args,
            data_collator=data_collator,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
        )

        trainer.train(resume_from_checkpoint=self.resume)

        metrics = trainer.evaluate(eval_dataset=test_dataset, metric_key_prefix="test")

        with open(self.metrics_file, "w") as f:
            json.dump(metrics, f, indent=2)

        trainer.save_model(self.model_dir)
        tokenizer.save_pretrained(self.model_dir)


@dataclass(frozen=True)
class Phi3Trainer:
    seed: int
    dataset_dirs: list[str]
    tokenizer_name: str
    model_params: Mapping[str, Any]
    training_params: Mapping[str, Any]
    model_dir: str
    checkpoint_dir: str
    masking_prob: float
    metrics_file: str
    resume: bool
    logger: Logger
    report_to: str = "none"

    def run(self) -> None:
        set_seed(self.seed)

        datasets = [load_from_disk(_dir) for _dir in self.dataset_dirs]
        train_dataset = concatenate_datasets([d[SplitKey.train] for d in datasets])
        eval_dataset = concatenate_datasets([d[SplitKey.valid] for d in datasets])
        test_dataset = concatenate_datasets([d[SplitKey.test] for d in datasets])

        tokenizer: PreTrainedTokenizerFast = AutoTokenizer.from_pretrained(
            self.tokenizer_name
        )

        model_config = Phi3Config(vocab_size=tokenizer.vocab_size, **self.model_params)
        model = Phi3ForCausalLM(model_config)

        # NOTE: We might want to use `DataCollatorForWholeWordMask`.
        # https://huggingface.co/docs/transformers/main_classes/data_collator#transformers.DataCollatorForWholeWordMask
        data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)

        training_args = TrainingArguments(
            seed=self.seed,
            output_dir=self.checkpoint_dir,
            save_safetensors=False,
            report_to=self.report_to,
            **self.training_params,
        )
        trainer = Trainer(
            model=model,
            args=training_args,
            data_collator=data_collator,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
        )

        trainer.train(resume_from_checkpoint=self.resume)

        metrics = trainer.evaluate(eval_dataset=test_dataset, metric_key_prefix="test")

        with open(self.metrics_file, "w") as f:
            json.dump(metrics, f, indent=2)

        trainer.save_model(self.model_dir)
        tokenizer.save_pretrained(self.model_dir)
