# trainer_module.py
# Encapsulates the training logic for both fine-tuning strategies.

from transformers import (
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    DataCollatorWithPadding,
)
from peft import get_peft_model, LoraConfig, TaskType
import torch
import config
from utils import print_trainable_parameters, compute_metrics


def execute_training(strategy, device, tokenizer, tokenized_train, tokenized_eval, num_labels):
    """
    A unified function to execute a training strategy ('full' or 'lora').
    Returns evaluation metrics and raw predictions for analysis.
    """
    is_lora = strategy == 'lora'
    output_dir = config.LORA_FINETUNE_CHECKPOINT_DIR if is_lora else config.FULL_FINETUNE_CHECKPOINT_DIR

    print(f"\n\n--- Strategy: {strategy.replace('_', ' ').title()} Fine-tuning ---")

    # --- Model Setup ---
    if is_lora:
        base_model = AutoModelForSequenceClassification.from_pretrained(
            config.MODEL_NAME, num_labels=num_labels
        ).to(device)
        lora_config = LoraConfig(
            task_type=TaskType.SEQ_CLS, r=config.LORA_R, lora_alpha=config.LORA_ALPHA,
            lora_dropout=config.LORA_DROPOUT, target_modules=config.LORA_TARGET_MODULES,
        )
        model = get_peft_model(base_model, lora_config)
    else:
        model = AutoModelForSequenceClassification.from_pretrained(
            config.MODEL_NAME, num_labels=num_labels
        ).to(device)

    print(f"Number of trainable parameters ({strategy.title()}):")
    print_trainable_parameters(model)

    # --- Training Arguments ---
    training_args = TrainingArguments(
        output_dir=output_dir,
        learning_rate=config.LEARNING_RATE,
        per_device_train_batch_size=config.TRAIN_BATCH_SIZE,
        per_device_eval_batch_size=config.EVAL_BATCH_SIZE,
        num_train_epochs=config.NUM_EPOCHS,
        weight_decay=config.WEIGHT_DECAY,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        # FIX: Explicitly disable FP16 to avoid MPS performance issues
        fp16=False,
    )

    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

    # --- Trainer Initialization ---
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_train,
        eval_dataset=tokenized_eval,
        tokenizer=tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
    )

    # --- Train and Evaluate ---
    print(f"\nStarting {strategy.title()} model training...")
    trainer.train()

    print(f"\nEvaluating {strategy.title()} fine-tuned model...")
    eval_results = trainer.evaluate()
    print(f"{strategy.title()} fine-tuning evaluation results:")
    print(eval_results)

    # --- Get Predictions for Error Analysis ---
    print(f"Generating predictions for {strategy.title()} model...")
    predictions_output = trainer.predict(tokenized_eval)

    return eval_results, predictions_output.predictions, predictions_output.label_ids

