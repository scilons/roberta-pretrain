import numpy as np
import torch
from transformers.data.data_collator import (
    DataCollatorForLanguageModeling,
    pad_without_fast_tokenizer_warning,
)
from typing import Any, Mapping


def _torch_collate_batch(examples, tokenizer, pad_to_multiple_of: int | None = None):
    """Collate `examples` into a batch, using the information in `tokenizer` for padding if necessary."""
    import torch

    # Tensorize if necessary.
    if isinstance(examples[0], list | tuple | np.ndarray):
        examples = [torch.tensor(e, dtype=torch.long) for e in examples]

    length_of_first = examples[0].size(0)

    # Check if padding is necessary.

    are_tensors_same_length = all(x.size(0) == length_of_first for x in examples)
    if are_tensors_same_length and (
            pad_to_multiple_of is None or length_of_first % pad_to_multiple_of == 0
    ):
        return torch.stack(examples, dim=0)

    # If yes, check if we have a `pad_token`.
    if tokenizer._pad_token is None:
        raise ValueError(
            "You are attempting to pad samples but the tokenizer you are using"
            f" ({tokenizer.__class__.__name__}) does not have a pad token."
        )

    # Creating the full tensor and filling it with our data.
    max_length = max(x.size(0) for x in examples)
    if pad_to_multiple_of is not None and (max_length % pad_to_multiple_of != 0):
        max_length = ((max_length // pad_to_multiple_of) + 1) * pad_to_multiple_of
    result = examples[0].new_full([len(examples), max_length], tokenizer.pad_token_id)
    for i, example in enumerate(examples):
        if tokenizer.padding_side == "right":
            result[i, : example.shape[0]] = example
        else:
            result[i, -example.shape[0]:] = example
    return result


class TokenLimitedDataCollatorForLanguageModeling(DataCollatorForLanguageModeling):
    def __init__(self, tokenizer, mlm, mlm_probability, max_length: int) -> None:
        self.max_length = max_length
        super().__init__(tokenizer, mlm, mlm_probability)

    def torch_call(
            self, examples: list[list[int] | Any | dict[str, Any]]
    ) -> dict[str, Any]:
        # Handle dict or lists with proper padding and conversion to tensor.
        if isinstance(examples[0], Mapping):
            batch = pad_without_fast_tokenizer_warning(
                self.tokenizer,
                examples,
                return_tensors="pt",
                pad_to_multiple_of=self.pad_to_multiple_of,
            )
        else:
            batch = {
                "input_ids": _torch_collate_batch(
                    examples, self.tokenizer, pad_to_multiple_of=self.pad_to_multiple_of
                )
            }

        # If special token mask has been preprocessed, pop it from the dict.
        special_tokens_mask = batch.pop("special_tokens_mask", None)
        if self.mlm:
            batch["input_ids"], batch["labels"] = self.torch_mask_tokens(
                batch["input_ids"], special_tokens_mask=special_tokens_mask
            )
            batch["input_ids"] = batch["input_ids"][: self.max_length]
            batch["labels"] = batch["labels"][: self.max_length]
        else:
            raise ValueError(
                "We do not support non-MLM training with this custom collator yet."
            )
        return batch


class PyTorchMLMCollator:
    def __init__(self, tokenizer, mlm_probability=0.15, max_length=512):
        self.tokenizer = tokenizer
        self.mlm_probability = mlm_probability
        self.max_length = max_length
        self.pad_token_id = tokenizer.pad_token_id
        self.mask_token_id = tokenizer.mask_token_id

    def __call__(self, examples):
        # Extract input_ids from examples
        if isinstance(examples[0], dict):
            input_ids = [example["input_ids"] for example in examples]
        else:
            input_ids = examples

        # Truncate to max_length
        input_ids = [ids[:self.max_length] for ids in input_ids]

        # Determine max length in this batch (but not exceeding max_length)
        batch_max_len = min(max(len(ids) for ids in input_ids), self.max_length)

        # Create tensors
        batch_size = len(input_ids)
        batch_input_ids = torch.full((batch_size, batch_max_len), self.pad_token_id, dtype=torch.long)
        batch_attention_mask = torch.zeros((batch_size, batch_max_len), dtype=torch.long)

        # Fill tensors with actual values
        for i, ids in enumerate(input_ids):
            length = min(len(ids), batch_max_len)
            batch_input_ids[i, :length] = torch.tensor(ids[:length])
            batch_attention_mask[i, :length] = 1

        # Create labels (copy of input_ids)
        batch_labels = batch_input_ids.clone()

        # Don't compute loss on padding tokens
        batch_labels[batch_attention_mask == 0] = -100

        # Create masking probability matrix
        probability_matrix = torch.full(batch_input_ids.shape, self.mlm_probability)

        # Don't mask special tokens - more elegant approach
        special_tokens_mask = torch.zeros_like(batch_input_ids, dtype=torch.bool)

        # Gather all valid special tokens
        token_ids = {
            'cls': self.tokenizer.cls_token_id,
            'sep': self.tokenizer.sep_token_id,
            'pad': self.tokenizer.pad_token_id,
            'bos': getattr(self.tokenizer, 'bos_token_id', None),
            'eos': getattr(self.tokenizer, 'eos_token_id', None),
            'mask': self.tokenizer.mask_token_id
        }

        # Create mask for all valid special tokens in one efficient operation
        for token_id in [t for t in token_ids.values() if t is not None]:
            special_tokens_mask |= (batch_input_ids == token_id)

        # Apply mask to probability matrix
        probability_matrix.masked_fill_(special_tokens_mask, value=0.0)

        # Apply random masking
        masked_indices = torch.bernoulli(probability_matrix).bool()
        batch_labels[~masked_indices] = -100  # Only compute loss on masked tokens

        # Replace masked indices with mask token
        batch_input_ids[masked_indices] = self.mask_token_id

        return {
            "input_ids": batch_input_ids,
            "attention_mask": batch_attention_mask,
            "labels": batch_labels
        }
