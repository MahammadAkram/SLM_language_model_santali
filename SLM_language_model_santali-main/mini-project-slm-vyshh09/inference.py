import os
import torch
import warnings
from transformers import AutoModelForCausalLM, AutoTokenizer, TextStreamer
import sys
import argparse

# --- 1. Configuration (now accepts model path from CLI) ---

parser = argparse.ArgumentParser(description="Run instruct inference")
parser.add_argument(
    "-m", "--model-path",
    default="../../models/qwen-3-instruct-en-tel-gom",
    help="Path to the pretrained model folder"
)
parser.add_argument(
    "--max-new-tokens",
    type=int,
    default=512,
    help="Maximum number of new tokens to generate"
)
parser.add_argument(
    "--device",
    choices=["cuda", "cpu", "auto"],
    default="auto",
    help="Device to run the model on ('auto' chooses cuda if available)"
)

args = parser.parse_args()
MODEL_PATH = os.path.expanduser(os.path.expandvars(args.model_path))
MAX_NEW_TOKENS = args.max_new_tokens
if args.device == "auto":
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
else:
    DEVICE = args.device

# Suppress the NVML warning if it appears
warnings.filterwarnings("ignore", message="Can't initialize NVML")

# --- 2. Custom Streamer ---
class CleanTextStreamer(TextStreamer):
    """
    A custom TextStreamer that handles the printing of tokens more cleanly,
    avoiding extra spaces typically added by default stream-decoding.
    """
    def __init__(self, tokenizer, skip_prompt=True):
        super().__init__(tokenizer, skip_prompt)
        self.tokenizer = tokenizer
        self.on_decode_step = self._on_decode_step  # Override the method

    def _on_decode_step(self, token_ids: torch.LongTensor, decoded_text: str, stream_end: bool):
        """
        Prints the decoded text without adding extra spaces.
        Handles special tokens and potential leading spaces from BPE.
        """
        if decoded_text and not stream_end:
            # Get the previous token and current token's decoded string
            previous_token = self.token_cache.get("prev_token_id")
            # If the current decoded text starts with a space, print it without a preceding space
            if decoded_text.startswith(" ") and previous_token is not None:
                sys.stdout.write(decoded_text)
            else:
                # Otherwise, print it normally
                sys.stdout.write(decoded_text)
        elif decoded_text and stream_end:
            # For the last token, just print it
            sys.stdout.write(decoded_text)

        sys.stdout.flush()

    def end(self):
        """Overrides the end method to add a newline at the end of the stream."""
        sys.stdout.write("\n")
        sys.stdout.flush()


def create_prompt(instruction):
    """
    Formats the user's input into the prompt template used during training.
    """
    return f"### Instruction:\n{instruction}\n\n### Response:\n"

# --- 3. Main Function with Custom Streamer ---
def main():
    print("🤖 Setting up the model. Please wait...")
    # Load the fine-tuned model and tokenizer
    try:
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_PATH,
            trust_remote_code=True,
            device_map="auto",
            torch_dtype=torch.float16 if torch.cuda.is_available() else None
        )
        model.eval()
        tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        
        # Use the custom CleanTextStreamer instead of TextStreamer
        streamer = CleanTextStreamer(tokenizer, skip_prompt=True)

    except Exception as e:
        print(f"Error loading the model or tokenizer: {e}")
        return

    print("Model loaded successfully. Start chatting! (type 'exit' or 'quit' to stop)")
    print("-" * 50)

    # Main chat loop
    while True:
        # Get user instruction
        instruction = input("Instruction: ")
        
        # Check for exit commands
        if instruction.lower() in ["exit", "quit"]:
            print("Exiting chat. Goodbye!")
            break

        # Get optional input
        # input_text = input("Input (optional): ")
        
        # Format the prompt
        prompt = create_prompt(instruction)

        # Tokenize the prompt
        inputs = tokenizer(prompt, return_tensors="pt", max_length=model.config.max_position_embeddings, truncation=True).to(DEVICE)

        # Remove token_type_ids if present
        if "token_type_ids" in inputs:
            del inputs["token_type_ids"]

        # Generate the response
        print("Response:", end=" ")
        with torch.no_grad():
            output_ids = model.generate(
                **inputs,
                max_new_tokens=MAX_NEW_TOKENS,
                do_sample=True,
                temperature=0.0001,
                top_k=50,
                top_p=1.0,
                streamer=streamer,
                pad_token_id=tokenizer.pad_token_id
            )
        
        print("-" * 50)

if __name__ == "__main__":
    main()