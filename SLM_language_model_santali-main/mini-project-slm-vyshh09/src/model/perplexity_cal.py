import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import numpy as np
import argparse
import logging
import random

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def load_and_sample_data(filepath, num_samples=10000):
    """
    Loads data from a file and randomly samples a specified number of lines.

    Args:
        filepath (str): The path to the data file.
        num_samples (int): The number of lines to randomly sample.

    Returns:
        list: A list of strings, where each string is a sampled line from the file.
    """
    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            lines = f.readlines()
        
        if len(lines) == 0:
            logging.warning(f"File is empty: {filepath}")
            return []

        # If the number of lines is less than num_samples, use all lines
        if len(lines) < num_samples:
            logging.warning(
                f"The number of lines in {filepath} ({len(lines)}) is less than "
                f"the required {num_samples} samples. Using all available lines."
            )
            return [line.strip() for line in lines]
        
        # Randomly sample lines
        sampled_lines = random.sample(lines, num_samples)
        return [line.strip() for line in sampled_lines]

    except FileNotFoundError:
        logging.error(f"Error: Data file not found at {filepath}")
        return None
    except Exception as e:
        logging.error(f"An error occurred while reading {filepath}: {e}")
        return None

def calculate_perplexity(model, tokenizer, data, device, loss_threshold=10.0):
    """
    Calculates the perplexity of a model on a given dataset, discarding outliers.

    Args:
        model: The pre-trained transformer model.
        tokenizer: The tokenizer for the model.
        data (list): A list of text strings.
        device (str): The device to run the model on ('cuda' or 'cpu').
        loss_threshold (float): Samples with a loss higher than this value will be discarded.

    Returns:
        float: The perplexity score. Returns -1.0 if an error occurs.
    """
    if not data:
        logging.warning("No data provided to calculate_perplexity. Returning -1.")
        return -1.0, 0

    model.eval()
    total_loss = 0
    total_tokens = 0
    outliers_discarded = 0
    samples_kept = 0
    
    with torch.no_grad():
        # Process one sample at a time to isolate and discard high-loss samples.
        for i, text in enumerate(data):
            if (i > 0) and (i % 1000 == 0):
                 logging.info(f"Processing sample {i}/{len(data)}...")

            if not text:
                continue

            try:
                # Tokenize the individual text
                encodings = tokenizer(text, return_tensors='pt', padding=True, truncation=True, max_length=512)
                input_ids = encodings.input_ids.to(device)
                attention_mask = encodings.attention_mask.to(device)

                # Skip if the sequence is too short to calculate loss
                if input_ids.shape[1] < 2:
                    continue
                
                # Get model outputs
                outputs = model(input_ids, attention_mask=attention_mask, labels=input_ids)
                
                loss = outputs.loss.item()
                
                # Check if the sample's loss exceeds the threshold
                if loss < loss_threshold:
                    # The loss is the average loss over tokens. Multiply by token count for total loss.
                    samples_kept += 1
                    num_tokens = attention_mask.sum().item()
                    total_loss += loss * num_tokens
                    total_tokens += num_tokens
                else:
                    outliers_discarded += 1
                    logging.warning(f"Discarding outlier (loss={loss:.2f}): '{text[:100]}...'")

            except Exception as e:
                logging.error(f"Error processing sample: '{text[:100]}...': {e}")
                continue # Skip sample if there's an error
    
    if outliers_discarded > 0:
        logging.warning(f"\nDiscarded {outliers_discarded} outlier samples with loss > {loss_threshold}.\n")
    
    if total_tokens == 0:
        logging.warning("No tokens were processed. Perplexity cannot be calculated.")
        return -1.0, 0
        
    # Calculate perplexity from the correctly calculated average loss
    average_loss = total_loss / total_tokens
    perplexity = torch.exp(torch.tensor(average_loss)).item()
    return perplexity, samples_kept

def main():
    """
    Main function to parse arguments and run the perplexity evaluation.
    """
    parser = argparse.ArgumentParser(description="Calculate perplexity of a pre-trained model.")
    parser.add_argument(
        '--model_name', 
        type=str, 
        required=True, 
        help="Name or path of the pre-trained model (e.g., 'gpt2', 'bert-base-uncased')."
    )
    parser.add_argument(
        '--validation_file', 
        type=str, 
        required=True, 
        help="Path to the validation data file."
    )
    parser.add_argument(
        '--test_file', 
        type=str, 
        required=True, 
        help="Path to the test data file."
    )
    parser.add_argument(
        '--num_samples', 
        type=int, 
        default=10000, 
        help="Number of data points to sample from each file."
    )
    parser.add_argument(
        '--batch_size', 
        type=int, 
        default=8, 
        help="Batch size for perplexity calculation (Note: not used for model pass due to 1-by-1 outlier detection)."
    )
    parser.add_argument(
        '--loss_threshold',
        type=float,
        default=10.0,
        help="Loss threshold to discard outlier samples. A loss of 10 is approx. a perplexity of 22000."
    )
    
    args = parser.parse_args()

    # Determine the device to use (GPU if available)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    logging.info(f"Using device: {device}")

    # Load pre-trained model and tokenizer
    try:
        logging.info(f"Loading model: {args.model_name}")
        model = AutoModelForCausalLM.from_pretrained(args.model_name).to(device)
        tokenizer = AutoTokenizer.from_pretrained(args.model_name)
        # Set pad token if it's not set
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
    except Exception as e:
        logging.error(f"Failed to load model or tokenizer '{args.model_name}': {e}")
        return

    # Load and sample data
    logging.info(f"Loading and sampling validation data from: {args.validation_file}")
    validation_data = load_and_sample_data(args.validation_file, args.num_samples)
    
    logging.info(f"Loading and sampling test data from: {args.test_file}")
    test_data = load_and_sample_data(args.test_file, args.num_samples)

    # Calculate and report perplexity
    if validation_data:
        logging.info("Calculating perplexity on validation set...")
        val_perplexity, val_samples_kept = calculate_perplexity(model, tokenizer, validation_data, device, args.loss_threshold)
        if val_perplexity != -1.0:
            print(f"\nValidation Perplexity: {val_perplexity:.4f}")
            print(f"Samples used: {val_samples_kept}/{len(validation_data)}")

    if test_data:
        logging.info("Calculating perplexity on test set...")
        test_perplexity, test_samples_kept = calculate_perplexity(model, tokenizer, test_data, device, args.loss_threshold)
        if test_perplexity != -1.0:
            print(f"\nTest Perplexity: {test_perplexity:.4f}")
            print(f"Samples used: {test_samples_kept}/{len(test_data)}\n")

if __name__ == '__main__':
    main()

