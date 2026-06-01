# Attention-Driven UNSW-NB15 Anomaly Detection

A full pipeline for network anomaly detection using UNSW-NB15 data, combining a 4-layer attention-enhanced LSTM autoencoder with One-Class SVM classification.

## 🚀 Key Features

- Preprocesses UNSW-NB15 parquet data with categorical encoding, normalization, and sequence creation
- Builds a stacked 4-layer LSTM autoencoder with an attention mechanism
- Applies distribution alignment normalization (DANorm) to latent features
- Extracts anomaly features from reconstruction error, reconstruction variance, and latent norms
- Uses One-Class SVM to detect anomalous network traffic
- Generates visualizations for training history, ROC curve, confusion matrix, and reconstruction error distributions

## 📁 Repository Contents

- `da-attnae-ens.ipynb` – Main notebook containing the full model pipeline
- `Report_iteration4.pdf` – Project report
- `requirements.txt` – Python package dependencies
- `.gitignore` – Ignored files for Git
- `LICENSE` – MIT license for the project

## ⚙️ Requirements

Install dependencies with:

```bash
pip install -r requirements.txt
```

## ▶️ Usage

1. Place the UNSW-NB15 training and testing parquet files in the environment, or update the paths in the notebook.
2. Open `da-attnae-ens.ipynb` and run the cells.

The current notebook uses these Kaggle-style default paths:

- `/kaggle/input/unswnb15/UNSW_NB15_training-set.parquet`
- `/kaggle/input/unswnb15/UNSW_NB15_testing-set.parquet`

## 📌 Notes

- The notebook expects a GPU-capable PyTorch environment by default. Change `device='cuda'` to `device='cpu'` if needed.
- Visual outputs are saved under `/kaggle/working/` when executed as written.

## 📚 Suggested GitHub Repo Title

**Attention-Driven UNSW-NB15 Anomaly Detection**
