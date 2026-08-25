# Implementation Roadmap (Locked)

Build from the ground up. Every phase produces a working, testable
component before the next one starts. No writing code for later
phases while earlier phases are unstable.

| Phase | Goal | Status |
|---|---|---|
| 1 | Project Foundation (structure, env, config, git, README) | **In progress** |
| 2 | Dataset & Validation (NETL loader, image-composition matching) | Not started |
| 3 | Image Preprocessing (SEM standardization) | Not started |
| 4 | Composition Processing (cleaning, normalization) | Not started |
| 5 | Dataset Builder (multimodal samples) | Not started |
| 6 | Baseline Models (composition-only, image-only) | Not started |
| 7 | Multimodal Model (image + composition branches, fusion, regression head) | Not started |
| 8 | Validation (LOOCV, 3 repeated runs, seed management) | Not started |
| 9 | Evaluation (RMSE, MAE, R², per-property, per-alloy-group) | Not started |
| 10 | Ablation Study (composition vs image vs multimodal) | Not started |
| 11 | Explainability (Grad-CAM, SHAP) | Not started |
| 12 | Scientific Validation (vs. Hall-Petch, precipitation, solid solution, phase strengthening) | Not started |
| 13 | Uncertainty Quantification (MC Dropout, prediction intervals) | Not started |
| 14 | Publication Assets (figures, tables, parity/SHAP/Grad-CAM plots) | Not started |
| 15 | Paper Writing | Not started |

Update the Status column as each phase completes — this table is the
source of truth for "where are we" across sessions.
