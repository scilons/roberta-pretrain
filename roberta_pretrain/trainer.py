import json
import os
from multiprocessing import cpu_count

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

from roberta_pretrain.custom_data_collator import (
    TokenLimitedDataCollatorForLanguageModeling, PyTorchMLMCollator,
)
from roberta_pretrain.dataset import SplitKey
from roberta_pretrain.utils import print_training_params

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
    sample_size: int | None = None

    def run(self) -> None:
        set_seed(self.seed)
        if "WANDB_API_KEY" in os.environ:
            import wandb
            wandb.init(
                project=self.training_params.get("wandb_project", "roberta-pretrain"),
                config={**self.model_params, **self.training_params},
                name=self.training_params.get("wandb_run_name", None),
                dir=self.training_params.get("wandb_dir", None),
            )

        datasets = [load_from_disk(_dir) for _dir in self.dataset_dirs]
        train_dataset = concatenate_datasets([d[SplitKey.train] for d in datasets])
        test_dataset = concatenate_datasets([d[SplitKey.test] for d in datasets])
        eval_dataset = concatenate_datasets([d[SplitKey.valid] for d in datasets])

        tokenizer: PreTrainedTokenizerFast = AutoTokenizer.from_pretrained(
            self.tokenizer_name
        )

        model_config = RobertaConfig(
            vocab_size=tokenizer.vocab_size, **self.model_params
        )
        model = RobertaForMaskedLM(model_config)

        print_training_params(
            self.training_params,
            self.model.config.to_dict() if hasattr(self, 'model') else None
        )

        data_collator = PyTorchMLMCollator(
            tokenizer=tokenizer,
            mlm_probability=self.masking_prob,
            max_length=512
        )

        # Convert HuggingFace datasets to PyTorch datasets
        class HFDataset(torch.utils.data.Dataset):
            def __init__(self, dataset):
                self.dataset = dataset

            def __len__(self):
                return len(self.dataset)

            def __getitem__(self, idx):
                return self.dataset[idx]

        num_workers = min(16, cpu_count())

        train_sampler = torch.utils.data.RandomSampler(train_dataset, num_samples=self.sample_size) if self.sample_size else None
        train_loader = DataLoader(
            HFDataset(train_dataset),
            batch_size=self.training_params.get("train_batch_size", 8),
            shuffle=True if train_sampler is None else False,
            collate_fn=data_collator,
            sampler=train_sampler,
            num_workers=num_workers,
            pin_memory=True,  # Add this for faster GPU transfer
            prefetch_factor=2,  # Add this for better performance
            persistent_workers=True
        )
        eval_sampler = torch.utils.data.RandomSampler(eval_dataset, num_samples=self.sample_size) if self.sample_size else None
        eval_loader = DataLoader(
            HFDataset(eval_dataset),
            batch_size=self.training_params.get("eval_batch_size", 8),
            shuffle=False,
            collate_fn=data_collator,
            sampler=eval_sampler,
            num_workers=num_workers,
            pin_memory=True,  # Add this for faster GPU transfer
            prefetch_factor=2,  # Add this for better performance
            persistent_workers=True
        )
        test_sampler = torch.utils.data.RandomSampler(test_dataset, num_samples=self.sample_size) if self.sample_size else None
        test_loader = DataLoader(
            HFDataset(test_dataset),
            batch_size=self.training_params.get("eval_batch_size", 8),
            shuffle=False,
            collate_fn=data_collator,
            sampler=test_sampler,
            num_workers=num_workers,
            pin_memory=True,  # Add this for faster GPU transfer
            prefetch_factor=2,  # Add this for better performance
            persistent_workers=True
        )

        # Setup device and model
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        # device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
        if torch.cuda.device_count() > 1:
            model = torch.nn.DataParallel(model)
        model.to(device)
        #     torch.distributed.init_process_group(backend="nccl")
        #     model = torch.nn.parallel.DistributedDataParallel(model.to(device))
        # else:
        #     model = model.to(device)

        # Setup mixed precision training
        scaler = torch.cuda.amp.GradScaler(enabled=self.training_params.get("fp16", False))
        
        # Training parameters
        learning_rate = self.training_params.get("learning_rate", 5e-5)
        num_epochs = self.training_params.get("num_train_epochs", 3)
        gradient_accumulation_steps = self.training_params.get("gradient_accumulation_steps", 1)
        max_grad_norm = self.training_params.get("max_grad_norm", 1.0)
        
        # Optimizer
        no_decay = ["bias", "LayerNorm.weight"]
        # Split the model parameters into two groups, one with weight decay and one without.
        # The parameters with weight decay are the ones that are not bias or layer-norm weights.
        # The parameters without weight decay are the bias and layer-norm weights.
        # This is a common practice in many transformer models.
        optimizer_grouped_parameters = [
            {
                "params": [p for n, p in model.named_parameters()
                          if not any(nd in n for nd in no_decay)],
                "weight_decay": self.training_params.get("weight_decay", 0.1),
            },
            {
                "params": [p for n, p in model.named_parameters()
                          if any(nd in n for nd in no_decay)],
                "weight_decay": 0.0,
            },
        ]
        
        optimizer = torch.optim.AdamW(
            optimizer_grouped_parameters, 
            lr=learning_rate,
            eps=self.training_params.get("adam_epsilon", 1e-6),
            betas=self.training_params.get("adam_betas", (0.9, 0.98))
        )

        # Learning rate scheduler
        num_training_steps = (len(train_loader) // gradient_accumulation_steps) * num_epochs
        warmup_steps = int(0.1 * num_training_steps)

        warmup_scheduler = torch.optim.lr_scheduler.LinearLR(
            optimizer,
            start_factor=0.01,  # Start from 1% instead of 10% for smoother transition
            end_factor=1.0,
            total_iters=warmup_steps
        )

        # Then create the cosine annealing scheduler
        cosine_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=num_training_steps - warmup_steps,
            eta_min=self.training_params.get("min_lr", 0.0)
        )

        # Combine them using SequentialLR (PyTorch 1.10+)
        scheduler = torch.optim.lr_scheduler.SequentialLR(
            optimizer,
            schedulers=[warmup_scheduler, cosine_scheduler],
            milestones=[warmup_steps]
        )
        
        # Load checkpoint if resuming
        start_epoch = 0
        if self.resume and os.path.exists(os.path.join(self.checkpoint_dir, "checkpoint.pt")):
            checkpoint = torch.load(os.path.join(self.checkpoint_dir, "checkpoint.pt"))
            model.load_state_dict(checkpoint['model_state_dict'])
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
            start_epoch = checkpoint['epoch']
            scaler.load_state_dict(checkpoint['scaler_state_dict'])
            self.logger.info(f"Resuming training from epoch {start_epoch}")

        # Training loop
        model.train()
        global_step = 0
        best_loss = float('inf')
        
        for epoch in range(start_epoch, num_epochs):
            epoch_loss = 0.0
            optimizer.zero_grad()
            
            for step, batch in enumerate(tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs}")):
                batch = {k: v.to(device) for k, v in batch.items()}
                
                # Forward pass with mixed precision
                with torch.cuda.amp.autocast(enabled=self.training_params.get("fp16", False)):
                    outputs = model(**batch)

                    loss = outputs.loss
                    if loss.dim() > 0:
                        loss = loss.mean()

                    # Scale loss for gradient accumulation
                    loss = loss / gradient_accumulation_steps

                scaler.scale(loss).backward()

                # Get the scalar loss value for logging (unscaled)
                loss_value = loss.item() * gradient_accumulation_steps
                epoch_loss += loss_value
                
                # Log loss
                if global_step % self.training_params.get("logging_steps", 10) == 0:
                    if "WANDB_API_KEY" in os.environ:
                        import wandb
                        wandb.log({
                            "train/loss": loss_value,
                            "train/lr": scheduler.get_last_lr()[0],
                            "epoch": epoch + (step + 1) / len(train_loader),
                            "step": global_step
                        })
                
                # Gradient accumulation and optimizer step
                if (step + 1) % gradient_accumulation_steps == 0 or (step + 1) == len(train_loader):
                    # Gradient clipping
                    if max_grad_norm > 0:
                        scaler.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)

                    # Optimizer step
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad()
                    scheduler.step()
                    global_step += 1

            # Calculate average epoch loss
            avg_epoch_loss = epoch_loss / len(train_loader)
            self.logger.info(f"Epoch {epoch+1} loss: {avg_epoch_loss:.4f}")
            if "WANDB_API_KEY" in os.environ:
                import wandb
                wandb.log({"train/epoch_loss": avg_epoch_loss, "epoch": epoch+1})
            

            if avg_epoch_loss < best_loss:
                best_loss = avg_epoch_loss

            model_to_save = model.module if hasattr(model, 'module') else model
            model_to_save.save_pretrained(self.model_dir)
            tokenizer.save_pretrained(self.model_dir)
            self.logger.info(f"New best model saved with loss: {best_loss:.4f}")
            
            # Save training state
            if self.checkpoint_dir:
                os.makedirs(self.checkpoint_dir, exist_ok=True)
                # Save latest checkpoint (overwrite each time)
                latest_checkpoint_path = os.path.join(self.checkpoint_dir, "checkpoint.pt")
                # Save epoch-specific checkpoint (keep all)
                epoch_checkpoint_path = os.path.join(self.checkpoint_dir, f"checkpoint_epoch_{epoch + 1}.pt")

                checkpoint_data = {
                    'epoch': epoch + 1,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'scheduler_state_dict': scheduler.state_dict(),
                    'scaler_state_dict': scaler.state_dict(),
                    'loss': avg_epoch_loss,
                    'global_step': global_step
                }

                torch.save(checkpoint_data, latest_checkpoint_path)
                torch.save(checkpoint_data, epoch_checkpoint_path)

            # Evaluation with validation set
            model.eval()
            eval_loss = 0.0
            with torch.no_grad():
                for batch in tqdm(eval_loader, desc=f"Evaluating (epoch {epoch + 1})"):
                    batch = {k: v.to(device) for k, v in batch.items()}
                    outputs = model(**batch)
                    loss = outputs.loss
                    if loss.dim() > 0:  # Same check as training loop
                        loss = loss.mean()
                    eval_loss += loss.item()
            avg_eval_loss = eval_loss / len(eval_loader)
            self.logger.info(f"Epoch {epoch + 1} eval loss: {avg_eval_loss:.4f}")
            if "WANDB_API_KEY" in os.environ:
                import wandb
                wandb.log({"eval/loss": avg_eval_loss, "epoch": epoch + 1})
            model.train()

        # Evaluation loop
        model.eval()
        total_loss = 0.0
        with torch.no_grad():
            for batch in tqdm(test_loader, desc="Evaluating"):
                batch = {k: v.to(device) for k, v in batch.items()}
                outputs = model(**batch)

                loss = outputs.loss
                if loss.dim() > 0:  # Same check as training loop
                    loss = loss.mean()
                    
                total_loss += loss.item()
        avg_loss = total_loss / len(test_loader)
        metrics = {"test_loss": avg_loss}
        if "WANDB_API_KEY" in os.environ:
            import wandb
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

        metrics = trainer.evaluate(
            eval_dataset=test_dataset,
            metric_key_prefix="test"
        )

        with open(self.metrics_file, "w") as f:
            json.dump(metrics, f, indent=2)

        trainer.save_model(self.model_dir)
        tokenizer.save_pretrained(self.model_dir)
