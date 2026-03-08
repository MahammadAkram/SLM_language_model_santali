import os
import logging
import math
from itertools import chain

import torch
from transformers import (
    AutoTokenizer,
    Gemma3TextConfig,
    Gemma3ForCausalLM,
    Trainer,
    TrainingArguments,
    DataCollatorForLanguageModeling,
)
from datasets import load_dataset, concatenate_datasets

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

# add near your other imports
import threading
import time
import os
import wandb
import psutil

# optional GPU monitoring
try:
    import pynvml
    pynvml.nvmlInit()
    NVML_AVAILABLE = True
except Exception:
    NVML_AVAILABLE = False

def start_resource_monitor(interval_sec: float = 5.0):
    """
    Starts a background thread that logs system + process metrics to wandb every `interval_sec` seconds.
    Returns a stop_event you should set() when preprocessing is done.
    """
    stop_event = threading.Event()
    proc = psutil.Process(os.getpid())

    def monitor_loop():
        step = 0
        while not stop_event.is_set():
            vm = psutil.virtual_memory()
            rss = proc.memory_info().rss  # bytes
            cpu = psutil.cpu_percent(interval=None)  # instant %
            per_cpu = psutil.cpu_percent(interval=None, percpu=True)
            gpu_mem_total = None
            gpu_mem_used = None
            if NVML_AVAILABLE:
                try:
                    # loop GPUs, sum usage
                    nv_gpus = pynvml.nvmlDeviceGetCount()
                    total_used = 0
                    total_mem = 0
                    for i in range(nv_gpus):
                        h = pynvml.nvmlDeviceGetHandleByIndex(i)
                        mem = pynvml.nvmlDeviceGetMemoryInfo(h)
                        total_used += mem.used
                        total_mem += mem.total
                    gpu_mem_used = total_used
                    gpu_mem_total = total_mem
                except Exception:
                    pass

            wandb.log(
                {
                    "sys/ram_total_bytes": vm.total,
                    "sys/ram_used_bytes": vm.used,
                    "sys/ram_used_percent": vm.percent,
                    "proc/rss_bytes": rss,
                    "sys/cpu_percent": cpu,
                    "sys/cpu_per_core": per_cpu,
                    "gpu/mem_used_bytes": gpu_mem_used,
                    "gpu/mem_total_bytes": gpu_mem_total,
                    "monitor/iteration": step,
                },
                commit=False,
            )
            step += 1
            time.sleep(interval_sec)

    t = threading.Thread(target=monitor_loop, name="wandb_resource_monitor", daemon=True)
    t.start()
    return stop_event

def create_dummy_files_and_tokenizer():
    """
    Creates dummy data files and a tokenizer for testing purposes.
    This helps ensure the script runs end-to-end without real data.
    """
    logger.info("Creating dummy files and tokenizer for demonstration.")
    os.makedirs("./data", exist_ok=True)
    os.makedirs("./tokenizer", exist_ok=True)

    # Create dummy data files
    with open("./data/english.txt", "w", encoding="utf-8") as f:
        f.write("This is a sample sentence in English.\n" * 1000)
        f.write("Language models are fascinating.\n" * 1000)
    with open("./data/telugu.txt", "w", encoding="utf-8") as f:
        f.write("ఇది తెలుగులో ఒక నమూనా వాక్యం.\n" * 1000)
        f.write("భాషా నమూనాలు అద్భుతమైనవి.\n" * 1000)
    with open("./data/konkani.txt", "w", encoding="utf-8") as f:
        f.write("हें कोंकणींत एक नमुनो वाक्य.\n" * 1000)
        f.write("भास मॉडेल अद्भुत आसात.\n" * 1000)
    # Create a dummy development/validation file
    with open("./data/dev.txt", "w", encoding="utf-8") as f:
        f.write("This is a development sentence for evaluation.\n" * 500)
        f.write("Evaluation is important for tracking model performance.\n" * 500)

    # Create a dummy BPE tokenizer
    try:
        from tokenizers import Tokenizer
        from tokenizers.models import BPE
        from tokenizers.trainers import BpeTrainer
        from tokenizers.pre_tokenizers import Whitespace

        dummy_tokenizer = Tokenizer(BPE(unk_token="<unk>"))
        dummy_tokenizer.pre_tokenizer = Whitespace()
        trainer = BpeTrainer(special_tokens=["<unk>", "<s>", "</s>", "<pad>", "<mask>"], vocab_size=64000)
        
        files = ["./data/english.txt", "./data/telugu.txt", "./data/konkani.txt"]
        dummy_tokenizer.train(files, trainer)
        
        # Save it in a way that AutoTokenizer can load it
        from transformers import PreTrainedTokenizerFast
        fast_tokenizer = PreTrainedTokenizerFast(tokenizer_object=dummy_tokenizer)
        fast_tokenizer.add_special_tokens({'pad_token': '<pad>', 'bos_token': '<s>', 'eos_token': '</s>'})
        fast_tokenizer.save_pretrained("./tokenizer")
        logger.info("Dummy tokenizer created and saved to ./tokenizer")

    except ImportError:
        logger.warning("`tokenizers` library not found. Cannot create a dummy tokenizer.")
        logger.warning("Please install it with: pip install tokenizers")

class PerplexityTrainer(Trainer):
    """
    A custom Trainer class to compute and log perplexity during evaluation.
    """
    def evaluate(self, *args, **kwargs):
        # Run the default evaluation
        metrics = super().evaluate(*args, **kwargs)
        
        # Calculate perplexity and add it to the metrics
        if "eval_loss" in metrics:
            try:
                perplexity = math.exp(metrics["eval_loss"])
                metrics["perplexity"] = perplexity
            except OverflowError:
                metrics["perplexity"] = float("inf")
                logger.warning("Encountered OverflowError when calculating perplexity. Setting to infinity.")
        
        return metrics

def main():
    wandb.init(project="gemma3-pretrain", job_type="preprocessing", name="gemma3-pretrain")
    monitor_stop = start_resource_monitor(interval_sec=5.0)

    # --- 1. Configuration ---
    
    # Paths
    # TODO: Replace these with the actual paths to your files and directories
    english_file = "./english/train.txt"
    telugu_file = "./telugu/train.txt"
    konkani_file = "./santali/train.txt"
    dev_file = "./validation_set.txt"
    tokenizer_path = "./sat_tokenizer"
    output_dir = "./gemma3-pretrain"

    # english_file = "./data/english.txt"
    # telugu_file = "./data/telugu.txt"
    # konkani_file = "./data/konkani.txt"
    # dev_file = "./data/dev.txt" # Path to your development/validation file
    # tokenizer_path = "./tokenizer" # Path to your trained tokenizer

    # Model configuration to get ~135M parameters
    model_config_params = {
        "hidden_size": 768,
        "num_hidden_layers": 6, # Reduced from 10 to compensate for larger vocab size
        "intermediate_size": 3584,
        "num_attention_heads": 12,
        "num_key_value_heads": 12, # Use MHA for a smaller model
        "max_position_embeddings": 2048,
        "tie_word_embeddings": True,
        "hidden_act":"silu",
    }
    
    # Training configuration
    training_args = TrainingArguments(
        output_dir=output_dir,
        overwrite_output_dir=True,
        num_train_epochs=1,
        per_device_train_batch_size=2,
        per_device_eval_batch_size=2, # Batch size for evaluation
        gradient_accumulation_steps=4,
        learning_rate=5e-5,
        weight_decay=0.01,
        lr_scheduler_type="cosine",
        warmup_ratio=0.03,
        logging_dir=f"{output_dir}/logs",
        logging_strategy="steps",
        logging_steps=10,
        save_strategy="steps",
        save_steps=1000, # Align saving with evaluation
        save_total_limit=3,
        fp16=True if torch.cuda.is_available() else False,
        dataloader_num_workers=4,
        report_to="wandb",
        run_name="gemma3-pretrain",
        eval_steps=1000, # Evaluate every 1000 steps
    )
    
    # --- 2. Setup WandB ---
    os.environ["WANDB_PROJECT"] = "gemma3-pretrain"
    os.environ["WANDB_LOG_MODEL"] = "checkpoint"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"

    # --- 3. Load Tokenizer ---
    logger.info(f"Loading tokenizer from {tokenizer_path}...")
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        logger.info("Pad token not set. Using EOS token as pad token.")
    
    vocab_size = len(tokenizer)
    logger.info(f"Tokenizer loaded with a vocabulary size of: {vocab_size}")

    # --- 4. Initialize Model ---
    logger.info("Initializing a new Qwen3 model from scratch...")
    config = Gemma3TextConfig(vocab_size=vocab_size, **model_config_params)
    model = Gemma3ForCausalLM(config)
    
    params = sum(p.numel() for p in model.parameters()) / 1_000_000
    logger.info(f"Model configured and initialized. Total parameters: {params:.2f}M")

    # --- 5. Load and Process Datasets ---
    logger.info("Loading and processing datasets by loading into memory...")
    
    # Load training data
    train_data_files = {'en': english_file, 'te': telugu_file, 'kn': konkani_file}
    en_dataset = load_dataset("text", data_files=train_data_files['en'], split="train")
    te_dataset = load_dataset("text", data_files=train_data_files['te'], split="train")
    kn_dataset = load_dataset("text", data_files=train_data_files['kn'], split="train")
    combined_dataset = concatenate_datasets([en_dataset, te_dataset, kn_dataset, kn_dataset, kn_dataset])
    shuffled_dataset = combined_dataset.shuffle(seed=42)
    logger.info("Training datasets combined and shuffled.")

    # Load evaluation data
    eval_dataset = load_dataset("text", data_files=dev_file, split="train")
    logger.info("Evaluation dataset loaded.")

    # --- 6. Tokenize and Group Texts ---
    block_size = model_config_params["max_position_embeddings"]

    def group_texts(examples):
        concatenated_examples = {k: list(chain(*examples[k])) for k in examples.keys()}
        total_length = len(concatenated_examples[list(examples.keys())[0]])
        if total_length < block_size:
            return {key: [] for key in concatenated_examples.keys()}
        total_length = (total_length // block_size) * block_size
        result = {
            k: [t[i : i + block_size] for i in range(0, total_length, block_size)]
            for k, t in concatenated_examples.items()
        }
        result["labels"] = result["input_ids"].copy()
        return result

    def tokenize_function(examples):
        return tokenizer(examples["text"], add_special_tokens=True)

    # Process training dataset
    tokenized_train_dataset = shuffled_dataset.map(
        tokenize_function, batched=True, num_proc=4, remove_columns=["text"]
    )
    lm_train_dataset = tokenized_train_dataset.map(group_texts, batched=True, num_proc=4)

    # Process evaluation dataset
    tokenized_eval_dataset = eval_dataset.map(
        tokenize_function, batched=True, num_proc=4, remove_columns=["text"]
    )
    lm_eval_dataset = tokenized_eval_dataset.map(group_texts, batched=True, num_proc=4)

    logger.info(f"Dataset processing complete. Texts grouped into blocks of {block_size}.")
    logger.info(f"Total training samples: {len(lm_train_dataset)}")
    logger.info(f"Total evaluation samples: {len(lm_eval_dataset)}")

    # --- 7. Initialize Trainer ---
    data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)
    
    trainer = PerplexityTrainer(
        model=model,
        args=training_args,
        train_dataset=lm_train_dataset,
        eval_dataset=lm_eval_dataset, # Pass the evaluation dataset
        tokenizer=tokenizer,
        data_collator=data_collator,
    )

    # --- 8. Start Training ---
    logger.info("Starting model pre-training...")
    trainer.train()
    logger.info("Training finished.")
    
    # --- 9. Save Final Model ---
    final_model_save_path = f"./gemma-3-pretrained-en-tel-sat"
    logger.info(f"Saving the final model to {final_model_save_path}")
    trainer.save_model(final_model_save_path)
    tokenizer.save_pretrained(final_model_save_path)
    logger.info("Script finished successfully.")
    
    monitor_stop.set()
    wandb.finish()

if __name__ == "__main__":
    SETUP_DUMMY_FILES = False
    if SETUP_DUMMY_FILES:
        create_dummy_files_and_tokenizer()
        
    main()

