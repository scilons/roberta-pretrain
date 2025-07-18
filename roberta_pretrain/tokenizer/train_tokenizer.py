import glob
import logging
import os
from pathlib import Path

from datasets import load_dataset, tqdm
from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.trainers import BpeTrainer
from tokenizers.pre_tokenizers import Whitespace, ByteLevel

logger = logging.getLogger(__name__)

# -------- CONFIG --------
SPECIAL_TOKENS = ["<s>", "<pad>", "</s>", "<unk>", "<mask>"]
# ------------------------

def train(data_dir: Path, output_dir: Path, vocab_size: int, parquet_column: str) -> Tokenizer:
    logging.info("🔍 Loading dataset from Parquet files...")
    parquet_files = sorted(glob.glob(os.path.join(data_dir, "*.parquet")))
    assert parquet_files, "No .parquet files found in data/"

    logging.info(f"Found {len(parquet_files)} files.")
    dataset = load_dataset(
        "parquet",
        data_files=parquet_files,
        split="train",
        streaming=True
    )

    # Text generator
    def text_iterator():
        for example in dataset:
            text = example.get(parquet_column)
            if text:
                yield text.replace("\n", " ").strip()

    # Initialize tokenizer
    tokenizer = Tokenizer(BPE())
    tokenizer.pre_tokenizer = ByteLevel()
    trainer = BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=SPECIAL_TOKENS,
        show_progress=True
    )
    logging.info("🔁 Training tokenizer from iterator...")
    tokenizer.train_from_iterator(text_iterator(max_examples=args.max_examples), trainer=trainer)
    # Save JSON tokenizer
    tokenizer.save(str(output_dir / "vocab.json"))
    # Wrap for Transformers
    from transformers import PreTrainedTokenizerFast
    hf_tokenizer = PreTrainedTokenizerFast(tokenizer_file=str(output_dir / "vocab.json"))
    hf_tokenizer.add_special_tokens({
        "bos_token": "<s>",
        "eos_token": "</s>",
        "unk_token": "<unk>",
        "pad_token": "<pad>",
        "mask_token": "<mask>",
    })
    hf_tokenizer.save_pretrained(str(output_dir))
    logging.info(f"✅ Tokenizer saved to: {output_dir}")

    return hf_tokenizer

if __name__ == "__main__":
    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s -   %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        level=logging.INFO,
        handlers=[logging.StreamHandler()]
    )

    import argparse
    parser = argparse.ArgumentParser(description="Train a tokenizer on a dataset of text files.")
    parser.add_argument("--data-dir", type=str, default="data", help="Directory containing the dataset files.")
    parser.add_argument("--text-column", type=str, default="text", help="Column name containing the text data.")
    parser.add_argument("--vocab-size", type=int, default=50265, help="Size of the vocabulary.")
    parser.add_argument("--output-dir", type=str, default="sciroberta-tokenizer", help="Directory to save the tokenizer.")
    args = parser.parse_args()

    hf_tokenizer = train(Path(args.data_dir), Path(args.output_dir), args.vocab_size, args.text_column)

    logging.info("Training complete! Tokenizer is ready for use.")
    logging.info(f"Tokenizer files saved in: {args.output_dir}")
    logging.info(f"Special tokens: {hf_tokenizer.special_tokens_map}")
    logging.info(f"Vocabulary size: {hf_tokenizer.vocab_size}")
