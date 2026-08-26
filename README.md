# Paper 3 — Metallurgically Interpretable Multimodal ML for 9% Cr Steels

Predicting mechanical properties (yield strength, UTS, elongation, reduction of area)
from paired SEM microstructure images and chemical composition, using an
interpretable multimodal model and checking whether the model's explanations
(Grad-CAM, SHAP) agree with established metallurgical strengthening mechanisms
(Hall-Petch, precipitation, solid solution, phase strengthening).

Dataset: NETL EDX 9% Cr Steels (HR, CPJ, P92 alloy groups).

## Status

## Status

Complete. All 15 phases of the implementation roadmap finished: dataset
validation, preprocessing, single-modality baselines (Stage A architecture
comparison), multimodal model, leave-one-alloy-out cross-validation,
ablation study, Grad-CAM and SHAP explainability, scientific validation
against metallurgical strengthening theory, Monte Carlo Dropout uncertainty
quantification, and publication figures/tables. This repository contains
the source code and configuration files; trained model checkpoints and
generated figures/tables are not included due to file size (available from
the corresponding author on request). See `docs/roadmap.md` for the full
phase breakdown.

## Setup

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

or with conda:

```bash
conda env create -f environment.yml
conda activate paper3-multimodal-9cr
```

Verify the environment:

```bash
python run.py
```

This should load every file in `configs/` and print a confirmation,
nothing else happens yet.

## Project structure

- `configs/` — all settings (dataset, model, training, evaluation, ablation, uncertainty).
  Nothing is hard-coded in the Python files.
- `data/raw/` — original NETL dataset, never modified.
- `data/processed/`, `data/intermediate/`, `data/metadata/` — pipeline outputs.
- `src/` — one subpackage per responsibility (data, preprocessing, models,
  training, validation, evaluation, explainability, scientific_validation,
  uncertainty, ablation, visualization, utils).
- `experiments/` — one folder per experiment run; never overwritten.
- `outputs/` — figures, tables, predictions, reports that feed the paper directly.
- `checkpoints/`, `logs/` — trained models and run logs.
- `tests/` — dataset loading, preprocessing, model forward pass, metrics.
- `docs/` — architecture notes, reproducibility guide.

See `docs/roadmap.md` for the full 15-phase implementation plan and
`docs/experiment_plan.md` for the 12 locked experiments and which paper
section each one supports.

## Reproducibility

Every run sets a random seed (`src/utils/seed.py`) and every config choice
lives in `configs/*.yaml`, not in code.
