import json
import torch
from collections.abc import Mapping
from dataclasses import dataclass
from logging import Logger
from typing import TYPE_CHECKING, Any

from datasets import concatenate_datasets, load_from_disk, tqdm
from torch.utils.data import DataLoader
from transformers import (
    AutoTokenizer,
    DataCollatorForLanguageModeling,
    Phi3Config,
    Phi3ForCausalLM,
    RobertaConfig,
    RobertaForMaskedLM,
    set_seed, TrainingArguments, Trainer,
)

import wandb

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

    def run(self) -> None:
        set_seed(self.seed)
        wandb.init(
            project=self.training_params.get("wandb_project", "roberta-pretrain"),
            config={**self.model_params, **self.training_params},
            name=self.training_params.get("wandb_run_name", None),
            dir=self.training_params.get("wandb_dir", None),
        )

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

        data_collator = TokenLimitedDataCollatorForLanguageModeling(
            tokenizer=tokenizer,
            mlm=True,
            mlm_probability=self.masking_prob,
            max_length=512,
        )

        # Convert HuggingFace datasets to PyTorch datasets
        class HFDataset(torch.utils.data.Dataset):
            def __init__(self, dataset):
                self.dataset = dataset

            def __len__(self):
                return len(self.dataset)

            def __getitem__(self, idx):
                return self.dataset[idx]

        train_loader = DataLoader(
            HFDataset(train_dataset),
            batch_size=self.training_params.get("per_device_train_batch_size", 8),
            shuffle=True,
            collate_fn=data_collator,
        )
        # eval_loader = DataLoader(
        #     HFDataset(eval_dataset),
        #     batch_size=self.training_params.get("per_device_eval_batch_size", 8),
        #     shuffle=False,
        #     collate_fn=data_collator,
        # )
        test_loader = DataLoader(
            HFDataset(test_dataset),
            batch_size=self.training_params.get("per_device_eval_batch_size", 8),
            shuffle=False,
            collate_fn=data_collator,
        )

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if torch.cuda.device_count() > 1:
            model = torch.nn.DataParallel(model)
        model.to(device)

        optimizer = torch.optim.AdamW(
            model.parameters(), lr=self.training_params.get("learning_rate", 5e-5)
        )
        num_epochs = self.training_params.get("num_train_epochs", 3)

        # Training loop
        model.train()
        for epoch in range(num_epochs):
            epoch_loss = 0.0
            for batch in tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs}"):
                batch = {k: v.to(device) for k, v in batch.items()}
                outputs = model(**batch)
                loss = outputs.loss
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                epoch_loss += loss.item()
                wandb.log({"train/loss": loss.item(), "epoch": epoch+1})
            avg_epoch_loss = epoch_loss / len(train_loader)
            self.logger.info(f"Epoch {epoch+1} loss: {avg_epoch_loss:.4f}")
            wandb.log({"train/epoch_loss": avg_epoch_loss, "epoch": epoch+1})

        # Evaluation loop
        model.eval()
        total_loss = 0.0
        with torch.no_grad():
            for batch in tqdm(test_loader, desc="Evaluating"):
                batch = {k: v.to(device) for k, v in batch.items()}
                outputs = model(**batch)
                loss = outputs.loss
                total_loss += loss.item()
        avg_loss = total_loss / len(test_loader)
        metrics = {"test_loss": avg_loss}
        wandb.log({"test/loss": avg_loss})
        wandb.finish()

        with open(self.metrics_file, "w") as f:
            json.dump(metrics, f, indent=2)

        model_to_save = model.module if hasattr(model, "module") else model
        model_to_save.save_pretrained(self.model_dir)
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
