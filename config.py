# config.py
# Central configuration file for the project.

# --- Model and Dataset Configuration ---
MODEL_NAME = "distilbert-base-uncased"
DATASET_NAME = "imdb"

# --- Training Hyperparameters ---
LEARNING_RATE = 2e-5
TRAIN_BATCH_SIZE = 16
EVAL_BATCH_SIZE = 16
NUM_EPOCHS = 3
WEIGHT_DECAY = 0.01

# --- LoRA Specific Configuration ---
LORA_R = 8
LORA_ALPHA = 16
LORA_DROPOUT = 0.1
LORA_TARGET_MODULES = ["q_lin", "v_lin"]

# --- Dataset Sampling ---
TRAIN_SAMPLES = 4000
EVAL_SAMPLES = 1000

# --- Directory Paths ---
RESULTS_DIR = "./results"
FIGURES_DIR = "./figures"
FULL_FINETUNE_CHECKPOINT_DIR = f"{RESULTS_DIR}/full_finetuning"
LORA_FINETUNE_CHECKPOINT_DIR = f"{RESULTS_DIR}/lora_finetuning"

