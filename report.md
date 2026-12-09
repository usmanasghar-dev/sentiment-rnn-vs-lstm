# Short Project Report: Scratch RNN vs. LSTM for Sentiment Classification

## 1. Dataset & Preparation Challenges
- **Dataset & Splits:** A social media sentiment dataset was mapped to 3 classes (`Negative` = 0, `Neutral` = 1, `Positive` = 2) and split into fixed **70% Train / 15% Validation / 15% Test** sets using a stratified split (`random_state=42`).
- **Challenges & Fixes:**
  1. **Mapping fine-grained emotions to 3 classes:** Raw emotion labels were grouped cleanly into `Negative`, `Neutral`, and `Positive` so the classifier could learn clear sentiment boundaries without majority-class collapse.
  2. **Class imbalance:** Balanced class weights were applied to `CrossEntropyLoss` so minority classes still received meaningful gradient updates.
  3. **Padding tokens:** Mean pooling over non-padding tokens (`tokens != <PAD>`) prevented trailing padding from diluting sentence representations.

## 2. Model Architectures (From Scratch)
- **Basic RNN (`ScratchRNN`):** Uses a learnable embedding layer, recurrent hidden updates $h_t = \tanh(x_t W_{xh} + h_{t-1} W_{hh} + b_h)$, dropout, masked mean pooling, and a linear output layer. Lightweight and fast per step, but more sensitive to vanishing/exploding gradients across sequences.
- **LSTM (`ScratchLSTM`):** Uses gated updates—input ($i_t$), forget ($f_t$), candidate cell ($g_t$), and output ($o_t$) gates—alongside a cell state $c_t = f_t \odot c_{t-1} + i_t \odot g_t$ and hidden state $h_t = o_t \odot \tanh(c_t)$ to better retain context over longer spans.

## 3. Test Set Results & Error Analysis
- **Held-Out Test Metrics (Identical Split):**
  - **Basic RNN:** Test Accuracy = **59.43%** (`0.5943`), Macro F1 = **0.5921**
  - **LSTM:** Test Accuracy = **62.26%** (`0.6226`), Macro F1 = **0.6037** (+2.83% accuracy and +0.0116 Macro F1 over Basic RNN)
- **Error Analysis:**
  - Clear `Positive` and `Negative` posts are generally classified well by both models.
  - On subtle or `Neutral`-leaning text, Basic RNN sometimes leans toward `Positive`, whereas LSTM captures the nuance slightly better.
  - Remaining errors happen on mixed, ambiguous, or context-heavy social media phrasing due to dataset size and the coarse 3-class mapping.
