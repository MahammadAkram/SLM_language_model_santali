#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Preprocess text file: cleaning, deduplication, sentence segmentation,
train/val/test split, and token statistics.

Usage:
    python preprocess.py input.txt --output_dir processed
"""

import sys
import os
import re
import random
import argparse
from nltk.tokenize import sent_tokenize
from collections import Counter


def clean_text(text: str) -> str:
    """Basic cleaning of text"""
    text = re.sub(r'\s+', ' ', text)        # collapse multiple spaces
    text = text.strip()
    return text


def get_token_stats(sentences):
    """
    Compute token statistics for a list of sentences
    without storing all tokens at once.
    """
    total_tokens = 0
    vocab = set()
    total_sentences = 0

    for s in sentences:
        words = s.split()
        total_tokens += len(words)
        vocab.update(words)
        total_sentences += 1

    avg_len = total_tokens / total_sentences if total_sentences else 0
    return total_sentences, total_tokens, len(vocab), avg_len


def preprocess_file(input_path: str, output_dir: str, split_ratio=(0.8, 0.1, 0.1), seed: int = 42):
    # Read input file
    with open(input_path, "r", encoding="utf-8") as f:
        raw_text = f.read()

    # Sentence segmentation
    sentences = sent_tokenize(raw_text)

    # Cleaning
    sentences = [clean_text(s) for s in sentences if s.strip()]

    # Deduplication
    sentences = list(dict.fromkeys(sentences))  # preserves order

    # Shuffle for splitting
    random.seed(seed)
    random.shuffle(sentences)

    n = len(sentences)
    n_train = int(split_ratio[0] * n)
    n_val = int(split_ratio[1] * n)

    train = sentences[:n_train]
    val = sentences[n_train:n_train+n_val]
    test = sentences[n_train+n_val:]

    # Save splits
    os.makedirs(output_dir, exist_ok=True)
    with open(os.path.join(output_dir, "train.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(train))
    with open(os.path.join(output_dir, "val.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(val))
    with open(os.path.join(output_dir, "test.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(test))

    # Collect stats
    stats = {}
    stats["train"] = get_token_stats(train)
    stats["val"] = get_token_stats(val)
    stats["test"] = get_token_stats(test)

    # Print & save stats
    print("\nToken Statistics:")
    header = f"{'Split':<8} {'#Sentences':>12} {'#Tokens':>12} {'VocabSize':>12} {'AvgLen':>12}"
    print(header)
    print("-" * len(header))

    lines = [header]
    for split, (sents, toks, vocab, avg) in stats.items():
        line = f"{split:<8} {sents:12d} {toks:12d} {vocab:12d} {avg:12.2f}"
        print(line)
        lines.append(line)

    with open(os.path.join(output_dir, "stats.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    print(f"\nPreprocessing complete. Output saved in {output_dir}")
    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Preprocess text data.")
    parser.add_argument("input", help="Path to input text file")
    parser.add_argument("--output_dir", default="processed", help="Directory to save splits")
    parser.add_argument("--train_ratio", type=float, default=0.8, help="Train split ratio")
    parser.add_argument("--val_ratio", type=float, default=0.1, help="Validation split ratio")
    parser.add_argument("--test_ratio", type=float, default=0.1, help="Test split ratio")
    args = parser.parse_args()

    if abs(args.train_ratio + args.val_ratio + args.test_ratio - 1.0) > 1e-6:
        sys.exit("Error: Split ratios must sum to 1.")

    preprocess_file(
        args.input,
        args.output_dir,
        split_ratio=(args.train_ratio, args.val_ratio, args.test_ratio),
    )
