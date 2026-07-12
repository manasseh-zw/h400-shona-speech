# CODE SNIPPET 5.5 / 5.6 — Wav2Vec2-BERT ASR Fine-Tuning (Shona)
# Isolated excerpts from run_w2v2_bert_finetune.py for dissertation inclusion.
# Each section is separated by a single banner comment.

# ═══════════════════ Infrastructure & Constants ═══════════════════

# The pipeline runs on Modal (serverless GPU cloud) with data and model
# volumes mounted into the container at /data and /model respectively.
BASE_MODEL_ID = "facebook/w2v-bert-2.0"
GPU_TYPE      = "L40S"

DATA_DIR_NAME_DEFAULT      = "wav_normalised"
METADATA_FILENAME_DEFAULT  = "metadata_normalized.csv"
FILE_EXTENSION_DEFAULT     = ".wav"
TEXT_COLUMN_DEFAULT        = "transcription"
FILE_NAME_COLUMN_DEFAULT   = "file_name"

# Special tokens for the CTC tokenizer
WORD_DELIMITER_TOKEN = "|"
UNK_TOKEN = "[UNK]"
PAD_TOKEN = "[PAD]"

# ═══════════════════ Training Function Signature ═══════════════════

# The training function receives all hyperparameters as arguments,
# making each run fully reproducible from its invocation alone.
def run_train_w2v2_bert(
    run_name: str = "sna-w2v2-bert-v1",
    force_reprocess: bool = False,
    data_dir_name: str = DATA_DIR_NAME_DEFAULT,
    metadata_filename: str = METADATA_FILENAME_DEFAULT,
    eval_fraction: float = 0.06,
    eval_max_samples: int = 300,
    seed: int = 3407,
    learning_rate: float = 5e-5,
    batch_size: int = 4,
    gradient_accumulation_steps: int = 4,    # effective batch = 4 × 4 = 16
    eval_batch_size: int = 4,
    max_steps: int = 5000,
    warmup_ratio: float = 0.1,
    eval_steps: int = 1000,
    save_steps: int = 1000,
    logging_steps: int = 50,
    save_total_limit: int = 3,
    gradient_checkpointing: bool = True,
    dataloader_num_workers: int = 2,
    num_train_epochs: float = 10.0,
    load_best_model_at_end: bool = True,
    metric_for_best_model: str = "wer",
): ...

# ═══════════════════ WER Evaluation Metric ═══════════════════

# Word Error Rate is the primary evaluation metric. Predictions are
# decoded from CTC logits and compared against ground-truth transcriptions.
metric = evaluate.load("wer")

def compute_metrics(pred):
    predictions = (
        pred.predictions[0]
        if isinstance(pred.predictions, tuple)
        else pred.predictions
    )
    pred_ids = np.argmax(predictions, axis=-1)

    label_ids = pred.label_ids.copy()
    label_ids[label_ids == -100] = processor.tokenizer.pad_token_id

    pred_str = processor.batch_decode(pred_ids)
    label_str = processor.batch_decode(label_ids, group_tokens=False)
    wer = metric.compute(predictions=pred_str, references=label_str)
    return {"wer": float(wer)}

# ═══════════════════ Model Initialisation ═══════════════════

# We load the pre-trained w2v-BERT 2.0 checkpoint and attach a CTC head
# sized to our Shona vocabulary. All dropout is zeroed because the dataset
# is small and we rely on early stopping instead.
model = Wav2Vec2BertForCTC.from_pretrained(
    BASE_MODEL_ID,
    attention_dropout=0.0,
    hidden_dropout=0.0,
    feat_proj_dropout=0.0,
    mask_time_prob=0.0,
    layerdrop=0.0,
    ctc_loss_reduction="mean",
    add_adapter=True,
    pad_token_id=processor.tokenizer.pad_token_id,
    vocab_size=len(processor.tokenizer),
)

# ═══════════════════ Trainer & TrainingArguments ═══════════════════

# The Trainer wraps the full training loop. TrainingArguments captures
# every knob — learning rate schedule, checkpointing, mixed precision,
# and the best-model selection criterion (lowest WER).
trainer = Trainer(
    model=model,
    data_collator=DataCollatorCTCWithPadding(processor=processor, padding=True),
    args=TrainingArguments(
        output_dir=str(output_dir),
        group_by_length=True,
        length_column_name="input_length",
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=eval_batch_size,
        gradient_accumulation_steps=gradient_accumulation_steps,
        eval_strategy="steps",
        save_strategy="steps",
        max_steps=max_steps,
        num_train_epochs=num_train_epochs,
        learning_rate=learning_rate,
        warmup_ratio=warmup_ratio,
        gradient_checkpointing=gradient_checkpointing,
        fp16=True,
        save_steps=save_steps,
        eval_steps=eval_steps,
        logging_steps=logging_steps,
        save_total_limit=save_total_limit,
        remove_unused_columns=False,
        dataloader_num_workers=dataloader_num_workers,
        dataloader_pin_memory=True,
        load_best_model_at_end=load_best_model_at_end,
        metric_for_best_model=metric_for_best_model,
        greater_is_better=False,
        seed=seed,
        label_names=["labels"],
    ),
    compute_metrics=compute_metrics,
    train_dataset=train_dataset,
    eval_dataset=eval_dataset,
    tokenizer=processor.feature_extractor,
)

trainer_stats = trainer.train()
trainer.save_model(str(final_dir))
processor.save_pretrained(str(final_dir))
