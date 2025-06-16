import argparse

from datasets import load_from_disk, DatasetDict, tqdm
from transformers import AutoTokenizer


def main(args):
    # === Load the dataset from disk ===
    print(f"📂 Loading dataset from: {args.dataset_path}")
    dataset = load_from_disk(args.dataset_path)

    splits = None
    if isinstance(dataset, DatasetDict) or hasattr(dataset, "keys"):
        splits = list(dataset.keys())

    # === Load the tokenizer only ===
    print(f"🔡 Loading tokenizer: {args.tokenizer_name}")
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_name)
    tokenizer_vocab_size = tokenizer.vocab_size
    print(f"✅ Tokenizer vocab size: {tokenizer_vocab_size}")

    print("🔍 Scanning dataset for invalid token IDs...")

    max_id_seen = -1
    violations = []
    if splits:
        for split in splits:
            print(f"\n🔍 Analyzing split: {split}")
            max_id_seen_split, violations_split = analyze_dataset(args, dataset[split], tokenizer_vocab_size)
            violations.extend(violations_split)
            max_id_seen = max(max_id_seen_split, max_id_seen)
    else:
        print("\n🔍 Analyzing dataset without splits")
        max_id_seen, violations = analyze_dataset(args, dataset, tokenizer_vocab_size)

    print(f"\n✅ Scan complete. Max token ID seen: {max_id_seen}")
    if violations:
        print(f"❗ Found {len(violations)} samples with token IDs >= vocab size ({tokenizer_vocab_size})")
    else:
        print("🎉 No invalid token IDs found.")


def analyze_dataset(args, dataset, tokenizer_vocab_size):
    # === Sample through the dataset and check max token ID ===
    max_id_seen = -1
    violations = []
    for i, item in tqdm(enumerate(dataset), desc="Scanning samples", total=len(dataset)):
        if args.max_samples and i >= args.max_samples:
            break

        input_ids = item["input_ids"]
        max_id = max(input_ids)

        if max_id >= tokenizer_vocab_size:
            violations.append((i, max_id))
            if args.verbose:
                print(f"❌ Invalid token ID in sample {i}: max_id = {max_id}")

        max_id_seen = max(max_id_seen, max_id)
    return max_id_seen, violations


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Check for invalid token IDs in a tokenized dataset.")
    parser.add_argument("--dataset-path", type=str, required=True, help="Path to the tokenized dataset")
    parser.add_argument("--tokenizer-name", type=str, required=True, help="Tokenizer to use (e.g., scilons/sciroberta)")
    parser.add_argument("--max-samples", type=int, default=None, help="Maximum number of samples to scan")
    parser.add_argument("--verbose", action="store_true", help="Print details for every invalid sample")

    args = parser.parse_args()
    main(args)
