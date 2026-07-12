# CODE SNIPPET 5.8 / 5.9 — F5-TTS Training Configuration
# Isolated excerpts from run_f5_shona_base.py (5.8) and
# run_f5_single_speaker.py (5.9) for dissertation inclusion.

# ═══════════════════ Multi-Speaker Base Constants ═══════════════════

# The base training uses all 46 classified speakers (~78 h) to build a
# Shona foundation model on a single A10G GPU via Modal.

GPU_TYPE      = "A10G"
SAMPLE_RATE   = 24000
HOP_LENGTH    = 256

DEFAULT_DATASET_SUBDIR     = "wav_normalised"
DEFAULT_METADATA_FILENAME  = "metadata_normalized.csv"
DEFAULT_RUN_NAME           = "shona_base_v1"
DEFAULT_BASE_CONFIG        = "configs/finetune_single_gpu.yaml"
DEFAULT_EPOCHS             = 3
DEFAULT_SAMPLE_EVERY_UPDATES = 1000
DEFAULT_SAMPLE_EVERY_EPOCHS  = 1
DEFAULT_SAMPLE_STEPS       = 32
MIN_F5_DURATION_SEC        = 0.3
MAX_F5_DURATION_SEC        = 30.0

# ═══════════════════ Base Config Generation ═══════════════════

# Reads a YAML template, patches in dataset paths, vocab, epoch count,
# and checkpoint cadence — then writes config.generated.yaml for train.py.

def _write_generated_config(
    *, dataset_subdir, run_name, prep_dir, run_dir,
    base_config, epochs, save_per_updates, ...
):
    config = _load_yaml(Path(REMOTE_WORKSPACE) / base_config)

    config["dataset"]["dir"]  = str(prep_dir)
    config["dataset"]["sample_rate"] = 24000

    # No LoRA for base training — full fine-tune
    config["model"]["vocab_path"] = str(prep_dir / "vocab.txt")
    config["model"]["use_lora"]   = False

    config["training"]["epochs"] = epochs
    config["training"]["batch_size_per_gpu"] = _recommended_batch_frames(prep_dir, 1600)

    # Align checkpoint saves with epoch boundaries
    estimated_updates_per_epoch = _estimate_updates_per_epoch(prep_dir, ...)
    config["checkpoint"]["save_per_updates"] = max(
        estimated_updates_per_epoch * sample_every_epochs, 1
    )

    _dump_yaml(run_dir / "config.generated.yaml", config)

# ═══════════════════ Single-Speaker LoRA Constants ═══════════════════

# The single-speaker script targets one speaker's export.  Key differences:
# LoRA enabled, higher epoch count (30), smaller batch frames, and a base
# checkpoint to warm-start from.

DEFAULT_SPEAKER_ID              = 1
DEFAULT_SPEAKER_GENDER          = "Female"
DEFAULT_BASE_CONFIG_LORA        = "configs/finetune_lora.yaml"
DEFAULT_BASE_MODEL_RUN          = ""       # e.g. "shona_base_v1"
DEFAULT_BASE_CHECKPOINT_SUBPATH = "checkpoints/model_last.pt"
DEFAULT_EPOCHS_LORA             = 30
DEFAULT_LEARNING_RATE           = 0.0      # 0 → use YAML default
DEFAULT_SAMPLE_EVERY_EPOCHS_LORA = 2

# ═══════════════════ LoRA Config Generation ═══════════════════

# Same flow as the base config writer but enables LoRA and injects the
# pretrained checkpoint so the model warm-starts from the foundation weights.

def _write_generated_config_lora(
    *, speaker_id, speaker_gender, run_name, prep_dir, run_dir,
    base_config, base_checkpoint_path, epochs, learning_rate, ...
):
    config = _load_yaml(Path(REMOTE_WORKSPACE) / base_config)

    config["dataset"]["dir"]  = str(prep_dir)
    config["dataset"]["sample_rate"] = 24000

    # LoRA adapter on top of frozen foundation model
    config["model"]["vocab_path"] = str(prep_dir / "vocab.txt")
    config["model"]["use_lora"]   = True
    if base_checkpoint_path is not None:
        config["model"]["pretrained_ckpt"] = str(base_checkpoint_path)

    config["training"]["epochs"] = epochs
    if learning_rate > 0:
        config["training"]["learning_rate"] = learning_rate
    config["training"]["batch_size_per_gpu"] = _recommended_batch_frames(prep_dir, 800)

    # Checkpoint cadence
    estimated_updates_per_epoch = _estimate_updates_per_epoch(prep_dir, ...)
    config["checkpoint"]["save_per_updates"] = max(
        estimated_updates_per_epoch * sample_every_epochs, 1
    )

    _dump_yaml(run_dir / "config.generated.yaml", config)
