# SMART-LoRA Faithfulness — TAFFC 2026

Code accompanying the manuscript:

> **Explanation Faithfulness Under Parameter-Efficient Fine-Tuning Mediates Human Trust in Arabic Deepfake-Text Detection: A SMART-LoRA Affective Analysis**
> Fouzi Harag, Ayoub Chabi, Khaled Shaalan, Yassine Himeur
> *IEEE Transactions on Affective Computing* (submitted, 2026)

The repository contains the full experimental pipeline: multi-temperature Arabic
corpus construction, full fine-tuning of AraBERT/CamelBERT, four PEFT strategies
(Standard LoRA, SMART-LoRA, mixed-temperature LoRA, contrastive LoRA), the
LIME/SHAP/Integrated-Gradients/Attention evaluation with NAOPC, and the scripts
that generate the paper's figures and tables.

Datasets, model checkpoints, logs, and result CSVs are **not** shipped. All paths
are resolved relative to the repository root, so scripts can be launched from any
working directory.

---

## Repository layout

| Path | Paper role |
|---|---|
| `config.py` | Shared model zoo, temperature settings, tuning grid, LoRA/XAI hyper-parameters, stage output paths |
| `data_loader.py` | Document-level tier-stratified 70/15/15 split (no document leakage) |
| `run_safe.py` | Atomic progress checkpoints / crash recovery used by every experiment |
| `dataset/preprocess_raw.py` | Raw Arabic `.txt` → `data/dataset_human.jsonl` (Title/Source + body segments) |
| `dataset/generate_datasets.py` | Ollama-based distortion generation → low/medium/high temperature JSONL |
| `baselines/experiment_baselines.py` | TF-IDF + Linear SVM / Logistic Regression detection floor (§6.2) |
| `baselines/xai_baselines.py` | LIME explanations for the lexical baselines |
| `full_finetune/experiment_tuning.py` | 2 models × 3 temperatures × 4 regularisation configs (§6.1, loss-gap figure) |
| `full_finetune/experiment_cv.py` | 5-fold document-level cross-validation (Fig. 8) |
| `full_finetune/experiment_cross_temp.py` | Cross-temperature generalisation matrix (Table II, heatmap) |
| `full_finetune/experiment_multi_seed.py` | Seed robustness (42/123/456) |
| `full_finetune/evaluate_best.py` | Test predictions, ROC/confusion inputs, per-distortion F1 |
| `full_finetune/experiment_errors_by_temp.py` | FP/FN error breakdown per temperature |
| `lora/experiment_lora.py` | Standard LoRA, rank ∈ {8, 16} × 3 seeds (Table III) |
| `lora/experiment_lora_smart.py` | SMART-LoRA with KL smoothness regulariser (Table IV) |
| `lora/run_mixed_temp.py` | Mixed-temperature LoRA (Table V) |
| `lora/run_contrastive.py` | Supervised contrastive LoRA (Table V) |
| `lora/run_lora_all.py` | Sequential driver for the Standard + SMART LoRA grid |
| `lora/run_xai_eval.py` | **Core NAOPC evaluation**: LIME, KernelSHAP, Integrated Gradients, Attention, LIME stability, cross-method agreement (Table VI) |
| `lora/merge_and_analyze.py` | Merges per-checkpoint XAI CSVs and recomputes summary tables |
| `lora/analyze_results.py` | Outlier-robust medians, method/config/label summaries, boxplot |
| `lora/make_xai_figures.py` | NAOPC vs F1, variant, temperature, stability and agreement figures |
| `xai/xai_temperature_comparison.py` | LIME/SHAP/Attention comparison across temperatures (Table VII, Fig. 7) |
| `xai/xai_aopc.py` | Standard AOPC faithfulness computation |
| `xai/xai_stability.py` | Five-seed LIME stability |
| `xai/xai_cross_model.py` | AraBERT vs CamelBERT explanation agreement |
| `analysis/plot_taffc_rev.py` | All TAFFC revision figures (`figures/taffc_rev/`, PNG + PDF) |
| `validate_environment.py` | Pre-flight checks: packages, GPU, Ollama, disk, atomic writes |

---

## Installation

Python 3.10–3.12 is recommended (the reported runs used
`transformers==4.46.2`, `peft==0.13.2`, `accelerate==1.1.1`).

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

The base models are downloaded from Hugging Face on first use:

- `aubmindlab/bert-base-arabertv2`
- `CAMeL-Lab/bert-base-arabic-camelbert-mix`

Dataset generation additionally requires a local
[Ollama](https://ollama.com/) server with the model configured in
`config.py` (`qwen2.5:7b-instruct-q4_K_M`):

```bash
ollama serve
ollama pull qwen2.5:7b-instruct-q4_K_M
```

Run the pre-flight check:

```bash
python validate_environment.py
```

---

## Data

Place the raw Arabic articles in `data/raw/` as UTF-8 `.txt` files named
`<Domain>_<title>.txt` (the prefix before the first `_` becomes the domain
label, e.g. `Politics_...txt`, `Sports_...txt`, `Tech_...txt`).

```bash
python dataset/preprocess_raw.py       # -> data/dataset_human.jsonl
python dataset/generate_datasets.py    # -> data/dataset_temp_{low,medium,high}.jsonl
```

`generate_datasets.py` distorts 30% of the human segments with the seven
distortion types in `config.DISTORTION_TYPES` and stores the generation
temperature/top-p metadata. Use `--subset N` for a quick smoke test or
`--force` to regenerate existing files.

Expected corpus scale for the paper: ~8,019 segments per temperature and
24,057 segments in total (low + medium + high).

---

## Run order

Every script is resumable: progress is written atomically to `state/`, so a
crashed run continues where it stopped when relaunched.

### 1. Baselines

```bash
python baselines/experiment_baselines.py
python baselines/xai_baselines.py
```

### 2. Full fine-tuning

```bash
python full_finetune/experiment_tuning.py
python full_finetune/experiment_cv.py --model arabert --dataset medium --config default --folds 5
python full_finetune/experiment_cross_temp.py --model arabert --config default
python full_finetune/experiment_multi_seed.py --model arabert --dataset medium --config default --seeds 42,123,456
python full_finetune/evaluate_best.py --model arabert --config default
python full_finetune/experiment_errors_by_temp.py --model arabert
```

`experiment_tuning.py` runs both AraBERT and CamelBERT across all three
temperatures by default; restrict with `--models arabert` and/or
`--temps low,medium,high`.

### 3. PEFT strategies

```bash
# Standard LoRA + SMART-LoRA (3 temperatures × ranks 8/16 × seeds 42/123/456)
python lora/run_lora_all.py

# Mixed-temperature and contrastive LoRA
python lora/run_mixed_temp.py
python lora/run_contrastive.py
```

Or run a single standard/SMART sweep:

```bash
python lora/experiment_lora.py --model arabert --temps low,medium,high
python lora/experiment_lora_smart.py --model arabert --temps low,medium,high
```

Checkpoints are written as `results/<stage>/ckpt_<variant>_<model>_<temp>_lora_r<rank>_seed<seed>/`.

### 4. XAI — full fine-tuned models (stage 07)

```bash
python xai/xai_temperature_comparison.py --model arabert
python xai/xai_aopc.py
python xai/xai_stability.py
python xai/xai_cross_model.py
```

These scripts load `results/02_full_finetune/ckpt_<model>` when it exists and
otherwise fall back to the base Hugging Face checkpoint (a warning is printed).
The tuning stage writes per-configuration directories such as
`ckpt_arabert_medium_default`; copy or link the checkpoint used as the paper's
primary full fine-tuned model to `ckpt_arabert`, or point the scripts at it with
`--checkpoint` (`xai_temperature_comparison.py`, `xai_aopc.py`,
`xai_stability.py`, `experiment_errors_by_temp.py`) or `--checkpoint-root`
(`xai_cross_model.py`).

### 5. XAI — NAOPC over all LoRA checkpoints (stage 08)

```bash
python lora/run_xai_eval.py                 # auto-discovers every LoRA ckpt_* under results/
python lora/merge_and_analyze.py            # merge per-checkpoint CSVs + summaries
python lora/analyze_results.py              # outlier-robust summaries + boxplot
python lora/make_xai_figures.py             # figures/xai/*.png
```

`run_xai_eval.py` evaluates 17 AI + 17 human test segments per temperature
(34 per temperature, 102 per checkpoint). Use `--ckpts name1,name2` to restrict
the sweep.

### 6. Paper figures

```bash
python analysis/plot_taffc_rev.py
```

Reads the stage directories under `results/` and writes 300-dpi PNG + vector PDF
to `figures/taffc_rev/`. If the derived
`results/taffc_rev_evidence/per_distortion_all_temps.csv` is absent, the script
rebuilds the per-distortion panel directly from
`results/10_predictions_and_errors/per_distortion_f1_arabert_*.csv`.

---

## Output tree

```
results/
├── 01_baselines/                 # TF-IDF SVM/LR + LIME baselines
├── 02_full_finetune/             # tuning, CV, cross-temp, multi-seed, checkpoints
├── 03_lora_standard/             # lora_tuning_results.csv + checkpoints
├── 04_lora_smart/                # lora_smart_results.csv + checkpoints
├── 05_lora_mixed/                # lora_mixed_results.csv + checkpoints
├── 06_contrastive/               # contrastive_results.csv + checkpoints
├── 07_xai_full_finetune/         # AOPC / stability / cross-model / temperature CSVs
├── 08_xai_lora_naopc/            # NAOPC per checkpoint + merged summary CSVs
└── 10_predictions_and_errors/    # test predictions, per-distortion F1, FP/FN
figures/
├── taffc_rev/                    # manuscript figures (PNG + PDF)
└── xai/                          # NAOPC supplementary figures
state/                            # crash-recovery JSON
logs/                             # run logs
```

---

## Reproducibility notes

- **Splits.** `data_loader.document_level_split` groups documents into AI-ratio
  tiers (low < 15%, medium 15–30%, high > 30%), shuffles within each tier with a
  fixed seed, and splits 70/15/15. Assertions guarantee that no `doc_id` appears
  in more than one split. The same split is reused by every model and PEFT
  variant.
- **NAOPC.** Implemented in `lora/run_xai_eval.py` as
  `(AOPC − AOPC_random) / (AOPC_optimal − AOPC_random)`, with 20 perturbation
  steps and a shared random ordering. Medians are reported because raw NAOPC
  contains numerical outliers.
- **Stability / agreement.** LIME stability is the Spearman rank correlation of
  feature rankings across five seeds; cross-method agreement is the top-5
  Jaccard overlap between LIME, SHAP, IG and Attention.
- **Two XAI sample sizes.** The stage-07 temperature comparison samples
  5 segments per distortion type + 5 human segments (40 per temperature). The
  stage-08 NAOPC sweep samples 17 AI + 17 human segments per temperature (34 per
  temperature). Both values are explicit in `config.py`.
- **Determinism.** Python/NumPy/PyTorch seeds are set per run; LoRA rank/seed
  sweeps use 42/123/456. GPU nondeterminism can still produce small metric
  fluctuations.
- **No leakage from generation.** Human segments and their AI-distorted
  counterparts stay in the same document; the document-level split prevents a
  source article from appearing in both training and test data.

---

## Citation

```bibtex
@article{harag2026smartlora,
  title   = {Explanation Faithfulness Under Parameter-Efficient Fine-Tuning
             Mediates Human Trust in Arabic Deepfake-Text Detection:
             A SMART-LoRA Affective Analysis},
  author  = {Harag, Fouzi and Chabi, Ayoub and Shaalan, Khaled and Himeur, Yassine},
  journal = {IEEE Transactions on Affective Computing},
  year    = {2026},
  note    = {Manuscript submitted}
}
```
