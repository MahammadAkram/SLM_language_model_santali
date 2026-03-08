import os
import json
import argparse
from transformers import PreTrainedTokenizerFast
from tokenizers.pre_tokenizers import Whitespace, ByteLevel
from tokenizers.models import BPE
from tokenizers import Tokenizer, pre_tokenizers


def build_vocab_from_merges(merges):
    """
    Creates a complete vocab file from BPE merge rules by first identifying
    all base characters and then adding merged tokens.
    """
    if merges and merges[0].startswith("#version:"):
        merges = merges[1:]

    # Step 1: Find all unique base characters from the merge rules.
    base_vocab = set()
    for merge in merges:
        token1, token2 = merge.split()
        base_vocab.add(token1.strip())
        base_vocab.add(token2.strip())

    # Step 2: Create the initial vocabulary from sorted base characters for consistency.
    # We also add special tokens here, which is a best practice.
    special_tokens = ["<s>", "</s>", "<unk>", "<pad>"]
    sorted_base = sorted(list(base_vocab))
    
    # It's good practice to have special tokens first.
    all_tokens = special_tokens + sorted_base
    
    vocab = {token: idx for idx, token in enumerate(all_tokens)}

    # Step 3: Add the merged tokens in the order they appear.
    # The index for new tokens will continue from where the base vocab left off.
    for merge in merges:
        token1, token2 = merge.split()
        merged_token = token1.strip() + token2.strip()
        if merged_token not in vocab:
            vocab[merged_token] = len(vocab)
            
    return vocab
def load_custom_tokenizer(tokenizer_path: str):
    """
    Load a custom tokenizer from the given path.
    This function is used to load the tokenizer for the model.
    """
    merge_file = os.path.join(tokenizer_path, "merges.txt")
    vocab_file = os.path.join(tokenizer_path, "vocab.json")
    tokenizer = Tokenizer(BPE(vocab=vocab_file, merges=merge_file))
    wrapped_tokenizer = PreTrainedTokenizerFast(
    tokenizer_object=tokenizer,
    unk_token="<unk>",
    pad_token="<pad>",
    bos_token="<s>",
    eos_token= "</s>",
    )
    # pre_tokenizer = pre_tokenizers.Sequence([Whitespace(), ByteLevel(use_regex=False)])
    pre_tokenizer = Whitespace()
    wrapped_tokenizer.pre_tokenizer = pre_tokenizer
    special_tokens = ["<s>", "</s>", "<unk>", "<pad>"]
    wrapped_tokenizer.add_special_tokens({"additional_special_tokens": special_tokens})
    return wrapped_tokenizer


def create_huggingface_tokenizer(merges_file_path, tokenizer_path):
    """ Create a HuggingFace tokenizer from a merges file.
    Args:
        merges_file_path (str): Path to the merges file.
        tokenizer_path (str): Path to save the tokenizer files.
    Returns:
        PreTrainedTokenizerFast: A HuggingFace tokenizer.
    """
    
    merges = []
    with open(merges_file_path, "r", encoding="utf-8") as f:
        merges = f.readlines()

    vocab = build_vocab_from_merges(merges)
    if not os.path.exists(tokenizer_path):
        os.makedirs(tokenizer_path)

    vocab_file_path = os.path.join(tokenizer_path, "vocab.json")
    with open(vocab_file_path, "w", encoding="utf-8") as f:
        json.dump(vocab, f, ensure_ascii=False)
    
    merges_file_path = os.path.join(tokenizer_path, "merges.txt")
    with open(merges_file_path, "w", encoding="utf-8") as f:
        for merge in merges:
            f.write(merge)
    tokenizer = load_custom_tokenizer(tokenizer_path)
    return tokenizer


if __name__ == "__main__":
    
    parser = argparse.ArgumentParser(description="Create a HuggingFace tokenizer from a merges file.")
    parser.add_argument("--merges_file_path", type=str, required=True, help="Path to the merges file.")
    parser.add_argument("--tokenizer_path", type=str, required=True, help="Path to save the tokenizer files.")
    args = parser.parse_args()
    
    tokenizer = create_huggingface_tokenizer(args.merges_file_path, args.tokenizer_path)
    os.makedirs(args.tokenizer_path, exist_ok=True)
    tokenizer.save_pretrained(args.tokenizer_path)

    print(f"Tokenizer created and saved to {args.tokenizer_path}")
    print("You can now use this tokenizer with HuggingFace models.")