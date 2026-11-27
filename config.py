"""
Shared configuration for the TAFFC SMART-LoRA / XAI faithfulness experiments.

All paths are resolved relative to the repository root, so every script can be
launched from any working directory:

    python full_finetune/experiment_tuning.py

Result directories follow the stage numbering used by the paper's figure and
table pipeline (see README.md).
"""
from pathlib import Path

# ── Paths ──────────────────────────────────────────────────────────────────────
BASE_DIR     = Path(__file__).resolve().parent
DATA_DIR     = BASE_DIR / "data"
RESULTS_DIR  = BASE_DIR / "results"
STATE_DIR    = BASE_DIR / "state"
LOGS_DIR     = BASE_DIR / "logs"
FIGURES_DIR  = BASE_DIR / "figures"

# Stage-specific result directories
RESULTS_BASELINES   = RESULTS_DIR / "01_baselines"
RESULTS_FULL        = RESULTS_DIR / "02_full_finetune"
RESULTS_LORA        = RESULTS_DIR / "03_lora_standard"
RESULTS_LORA_SMART  = RESULTS_DIR / "04_lora_smart"
RESULTS_LORA_MIXED  = RESULTS_DIR / "05_lora_mixed"
RESULTS_CONTRASTIVE = RESULTS_DIR / "06_contrastive"
RESULTS_XAI_FULL    = RESULTS_DIR / "07_xai_full_finetune"
RESULTS_XAI_LORA    = RESULTS_DIR / "08_xai_lora_naopc"
RESULTS_PREDICTIONS = RESULTS_DIR / "10_predictions_and_errors"

for _d in [
    DATA_DIR, STATE_DIR, LOGS_DIR, FIGURES_DIR,
    RESULTS_BASELINES, RESULTS_FULL, RESULTS_LORA, RESULTS_LORA_SMART,
    RESULTS_LORA_MIXED, RESULTS_CONTRASTIVE, RESULTS_XAI_FULL,
    RESULTS_XAI_LORA, RESULTS_PREDICTIONS,
]:
    _d.mkdir(parents=True, exist_ok=True)

# ── Model Zoo ──────────────────────────────────────────────────────────────────
MODEL_CHOICES = {
    "arabert":       "aubmindlab/bert-base-arabertv2",
    "camelbert-msa": "CAMeL-Lab/bert-base-arabic-camelbert-mix",
    "camelbert-ca":  "CAMeL-Lab/bert-base-arabic-camelbert-ca",
    "camelbert-mix": "CAMeL-Lab/bert-base-arabic-camelbert-mix",
}

# Primary models for the experiments
PRIMARY_MODELS = ["arabert", "camelbert-msa"]

# ── Dataset temperature configs ────────────────────────────────────────────────
DATASET_TEMPS = {
    "low":    {"file": "dataset_temp_low.jsonl",    "temp": 0.1,  "top_p": 0.5},
    "medium": {"file": "dataset_temp_medium.jsonl", "temp": 0.7,  "top_p": 0.9},
    "high":   {"file": "dataset_temp_high.jsonl",   "temp": 1.5,  "top_p": 1.0},
}

TEMP_KEYS = ["low", "medium", "high"]

# ── Full fine-tuning grid ──────────────────────────────────────────────────────
TUNING_GRID = [
    {"name": "default",    "lr": 2e-5, "wd": 0.01, "dropout": 0.1, "freeze": 0},
    {"name": "lower_lr",   "lr": 1e-5, "wd": 0.01, "dropout": 0.1, "freeze": 0},
    {"name": "strong_reg", "lr": 2e-5, "wd": 0.1,  "dropout": 0.3, "freeze": 0},
    {"name": "best_reg",   "lr": 1e-5, "wd": 0.1,  "dropout": 0.3, "freeze": 2},
]

# ── Training defaults (full fine-tuning) ───────────────────────────────────────
SEED                = 42
SEEDS               = [42, 123, 456]
MAX_LEN             = 128
MIN_SENTENCE_WORDS  = 10
NUM_LABELS          = 2
BATCH_SIZE_TRAIN    = 16
BATCH_SIZE_EVAL     = 32
NUM_EPOCHS          = 10
WARMUP_RATIO        = 0.1
EARLY_STOP_PATIENCE = 3
LOGGING_STEPS       = 50

# ── LoRA defaults ──────────────────────────────────────────────────────────────
LORA_CONFIGS = [
    {
        "name": "lora_r8",
        "r": 8,
        "lora_alpha": 16,
        "lora_dropout": 0.1,
        "target_modules": ["query", "value"],
        "lr": 1e-4,
        "wd": 0.1,
    },
    {
        "name": "lora_r16",
        "r": 16,
        "lora_alpha": 32,
        "lora_dropout": 0.1,
        "target_modules": ["query", "value"],
        "lr": 1e-4,
        "wd": 0.1,
    },
]

LORA_EPOCHS            = 3
LORA_BATCH_SIZE_TRAIN  = 32
LORA_BATCH_SIZE_EVAL   = 64
DATALOADER_NUM_WORKERS = 0

# ── Split ratios ───────────────────────────────────────────────────────────────
TRAIN_RATIO = 0.70
VAL_RATIO   = 0.15
TEST_RATIO  = 0.15

# ── Distortion taxonomy (same 7 types) ─────────────────────────────────────────
DISTORTION_TYPES = [
    "fabrication", "exaggeration", "false_attribution",
    "transition_overuse", "formal_intro",
    "misleading_simplification", "false_causation"
]

# ── Ollama (dataset generation) ────────────────────────────────────────────────
OLLAMA_URL   = "http://localhost:11434/api/generate"
OLLAMA_MODEL = "qwen2.5:7b-instruct-q4_K_M"

# ── XAI ────────────────────────────────────────────────────────────────────────
# 07_xai_full_finetune: 5 segments per distortion type (7) + 5 human = 40 / temp
XAI_SAMPLE_PER_TEMP   = 40
XAI_SAMPLE_PER_TYPE   = 5

# 08_xai_lora_naopc: 17 AI + 17 human = 34 segments / temperature (102 per checkpoint)
XAI_NAOPC_SAMPLE_PER_TEMP = 17

XAI_NUM_LIME_FEATURES = 10
XAI_NUM_LIME_SAMPLES  = 500
XAI_STABILITY_RUNS    = 5
XAI_AOPC_STEPS        = 20
XAI_BACKGROUND_SHAP   = 50
XAI_IG_STEPS          = 50
XAI_SEED_VALUES       = [42, 123, 456, 789, 1111]
