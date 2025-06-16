import argparse

from datasets import load_from_disk
from transformers import AutoTokenizer


def main(args):
    # === Load the dataset from disk ===
    print(f"📂 Loading dataset from: {args.dataset_path}")
    dataset = load_from_disk(args.dataset_path)

    # === Load the tokenizer only ===
    print(f"🔡 Loading tokenizer: {args.tokenizer_name}")
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_name)
    tokenizer_vocab_size = tokenizer.vocab_size
    print(f"✅ Tokenizer vocab size: {tokenizer_vocab_size}")

    # === Sample through the dataset and check max token ID ===
    max_id_seen = -1
    violations = []

    print("🔍 Scanning dataset for invalid token IDs...")
    for i, item in enumerate(dataset):
        if args.max_samples and i >= args.max_samples:
            break

        input_ids = item["input_ids"]
        max_id = max(input_ids)

        if max_id >= tokenizer_vocab_size:
            violations.append((i, max_id))
            if args.verbose:
                print(f"❌ Invalid token ID in sample {i}: max_id = {max_id}")

        max_id_seen = max(max_id_seen, max_id)

    print(f"\n✅ Scan complete. Max token ID seen: {max_id_seen}")
    if violations:
        print(f"❗ Found {len(violations)} samples with token IDs >= vocab size ({tokenizer_vocab_size})")
    else:
        print("🎉 No invalid token IDs found.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Check for invalid token IDs in a tokenized dataset.")
    parser.add_argument("--dataset_path", type=str, required=True, help="Path to the tokenized dataset")
    parser.add_argument("--tokenizer_name", type=str, required=True, help="Tokenizer to use (e.g., scilons/sciroberta)")
    parser.add_argument("--max_samples", type=int, default=None, help="Maximum number of samples to scan")
    parser.add_argument("--verbose", action="store_true", help="Print details for every invalid sample")

    args = parser.parse_args()
    main(args)
