#!/usr/bin/env python
# -*- coding: utf-8 -*-

import argparse
import sys
import logging
from collections import Counter
import re
from transformers import AutoTokenizer
from tqdm import tqdm

# Set up logging for informative output
logging.basicConfig(level=logging.INFO, format='%(message)s')
logger = logging.getLogger(__name__)

def main():
    """Main function to parse arguments and run the evaluation."""
    parser = argparse.ArgumentParser(
        description="Evaluate token coverage of a Hugging Face tokenizer on a test corpus."
    )
    parser.add_argument(
        '--tokenizer-path', '-t', type=str, required=True,
        help="Path to the local directory containing the tokenizer files (e.g., tokenizer.json, merges.txt, vocab.json)."
    )
    parser.add_argument(
        '--test-corpus', '-c', type=str, required=True,
        help="Path to the test corpus file."
    )
    args = parser.parse_args()

    # Load tokenizer from local directory
    try:
        tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_path)
        logger.info(f"Loaded tokenizer from {args.tokenizer_path}")
    except Exception as e:
        logger.error(f"Error loading tokenizer: {e}. Please ensure the directory contains all necessary files and is HF compatible.")
        sys.exit(1)

    # First pass: Get the total number of lines for tqdm's progress bar
    try:
        with open(args.test_corpus, 'r', encoding='utf-8') as f:
            total_lines = sum(1 for line in f)
        logger.info(f"Test corpus has {total_lines} lines. Starting evaluation pass...")
    except FileNotFoundError as e:
        logger.error(f"Error: {e}. Please check the file path for the test corpus.")
        sys.exit(1)

    # Initialize counters for the entire corpus
    word_counts = Counter()
    token_counts = Counter()
    total_tokens = 0
    words_with_subwords = 0
    oov_words = 0
    total_original_chars = 0
    
    # Second pass: Process test corpus with a tqdm progress bar
    try:
        with open(args.test_corpus, 'r', encoding='utf-8') as f:
            for line in tqdm(f, total=total_lines, desc="Evaluating Corpus"):
                # Normalize line to lowercase
                line = line.lower()
                
                # Pre-tokenize the line into words based on whitespace and punctuation
                words_in_line = re.findall(r'\b\w+\b', line)
                if not words_in_line:
                    continue
                
                # Evaluate each word in the line
                for word in words_in_line:
                    word_counts[word] += 1
                    total_original_chars += len(word)
                    
                    # Tokenize the single word
                    tokens = tokenizer.tokenize(word)
                    total_tokens += len(tokens)
                    
                    # Check for OOV and subwords
                    is_oov = False
                    for token in tokens:
                        token_counts[token] += 1
                        if tokenizer.unk_token and token == tokenizer.unk_token:
                            is_oov = True
                    
                    if is_oov:
                        oov_words += 1
                    
                    # Check for subwords
                    if len(tokens) > 1 and not is_oov:
                        words_with_subwords += 1

    except FileNotFoundError as e:
        logger.error(f"Error: {e}. Please check the file path for the test corpus.")
        sys.exit(1)

    # Calculate and display metrics
    total_words = sum(word_counts.values())

    # Ensure no division by zero
    oov_rate = (oov_words / total_words) * 100 if total_words > 0 else 0
    subword_percentage = (words_with_subwords / total_words) * 100 if total_words > 0 else 0
    avg_tokens_per_word = total_tokens / total_words if total_words > 0 else 0
    avg_token_length = (sum(len(t) * c for t, c in token_counts.items()) / total_tokens) if total_tokens > 0 else 0
    compression_ratio = total_original_chars / total_tokens if total_tokens > 0 else 0

    # Report results
    print("\n" + "="*40)
    print("✨ **Tokenizer Coverage Evaluation Report** ✨")
    print("="*40)
    print(f"**Total words in test corpus:** {total_words}")
    print(f"**Total tokens generated:** {total_tokens}")
    print("-" * 40)
    print(f"**Out-of-Vocabulary (OOV) Rate:** {oov_rate:.2f}% ({oov_words}/{total_words})")
    print(f"**Subword Percentage:** {subword_percentage:.2f}% ({words_with_subwords}/{total_words})")
    print("-" * 40)
    print(f"**Average Tokens per Word:** {avg_tokens_per_word:.2f}")
    print(f"**Average Token Length (chars):** {avg_token_length:.2f}")
    print(f"**Compression Ratio (Original Chars / Tokens):** {compression_ratio:.2f}")
    print("="*40)
    print("✅ **Evaluation complete.**")

if __name__ == '__main__':
    if sys.version_info < (3, 0):
        print("Please use Python 3 to run this script.", file=sys.stderr)
        sys.exit(1)
    main()
