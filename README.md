# Scratch RNN vs. LSTM — Sentiment Classification

This repository compares a **Basic RNN** and an **LSTM** implemented from scratch in PyTorch for 3-class sentiment classification (`Negative`, `Neutral`, `Positive`) on a social media sentiment dataset using identical **Train / Validation / Test** splits.

## Project Structure
- `data/` — Fixed `train.csv`, `val.csv`, and `test.csv` splits (`70% / 15% / 15%`).
- `weights/` — Saved trained weights (`rnn_model.pt`, `lstm_model.pt`) and vocabulary (`vocab.json`).
- `results/` — Training & validation plots (`training_curves.png`) and held-out test predictions (`sample_predictions.csv`).
- `public/` — Static web demo (`index.html`) and output assets for Vercel deployment.
- `report.md` — Short report covering dataset challenges, architectures, test metrics, and error analysis.

## Test Set Results
Evaluated on the same held-out test split:

| Model | Test Accuracy | Macro F1-Score |
| :--- | :---: | :---: |
| **Basic RNN (from scratch)** | 0.5943 (59.43%) | 0.5921 |
| **LSTM (from scratch)** | 0.6226 (62.26%) | 0.6037 |

## How to Run / Reproduce
1. Open the training notebook in **Google Colab** and mount Google Drive.
2. Place the dataset in your project folder and run the data cleaning & stratified split script (`random_state=42`).
3. Train `ScratchRNN` and `ScratchLSTM` from scratch with class-weighted loss and masked mean pooling.
4. Save checkpoints to `weights/` and evaluation outputs (`training_curves.png`, `sample_predictions.csv`) to `results/`.

## Links
- **GitHub Repository:** https://github.com/usmanasghar-dev/sentiment-rnn-vs-lstm
- **Live Demo (Vercel):** `https://your-project-name.vercel.app`
- **Presentation Video (YouTube):** `https://youtu.be/your-video-id`
