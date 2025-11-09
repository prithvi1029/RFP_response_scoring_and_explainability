# 🧠 RFP Response Scoring using Bi‑LSTM, BERT, and Phrase‑Level Explainability  
*(Healthcare Domain)*

This project develops an intelligent scoring system to evaluate **RFP (Request for Proposal)** responses using **deep learning** and **explainable AI**.  
It combines **Bi‑LSTM**, **BERT embeddings**, and **custom SHAP‑based phrase‑level explainability** to highlight influential phrases that impact model predictions.

---

## 🎯 Objective

To automatically predict and interpret RFP response scores based on textual data extracted from PDFs in the **healthcare domain**, improving efficiency and transparency in the RFP evaluation process.

---

## 🧩 Key Features

- **Text Understanding:** Uses `BERT` (multilingual) for contextual embeddings and sentiment capture.
- **Sequence Modeling:** Integrates `Bi‑LSTM` with attention for deeper sequential understanding.
- **Explainability:** Applies **custom SHAP (local explainability)** and **phrase masking** to highlight positive/negative score‑impacting phrases.
- **Fine‑Tuning:** Adapts pretrained `BERT` layers for healthcare‑specific text.
- **Multi‑Stage Explainability:**
  1. Word‑level SHAP highlighting.
  2. Phrase‑level masking (1‑, 2‑, and 3‑word spans).
  3. Visualization of impactful terms for each response.

---

## 🏗️ Project Structure

| Notebook | Description |
|-----------|-------------|
| **`1_BERT_SHAP_Explainability.ipynb`** | Explains text predictions using SHAP with pretrained BERT. |
| **`2_FineTuned_BERT_SHAP.ipynb`** | Fine‑tunes BERT for binary RFP scoring and generates SHAP text plots. |
| **`3_Phrase_Level_Importance.ipynb`** | Implements phrase masking (1‑3 word sequences) to quantify local importance. |
| **`4_Selective_Layer_Unfreezing.ipynb`** | Unfreezes top BERT layers for domain adaptation and phrase importance computation. |

---

## ⚙️ Workflow

1. **Data Preparation:**  
   - Synthetic dataset of 10 RFP‑like sentences with assigned scores (0–10).  
   - Scores are binarized for classification tasks.

2. **Model Training (Fine‑Tuned BERT):**  
   - `bert-base-multilingual-cased` pretrained model.  
   - Final classification head fine‑tuned using `AdamW` optimizer.  
   - Trained for 3 epochs with selective layer unfreezing.

3. **Explainability Stages:**
   - **Global:** SHAP summary and text plots.  
   - **Local:** Phrase masking (1–3 continuous words) → score change observed → phrase importance derived.

4. **Output:**  
   - Phrase‑level SHAP visualization for interpretability.  
   - CSV output of phrase importance scores.

---

## 📊 Results and Insights

- Generated **phrase‑level importance tables** showing which parts of a response influenced the predicted score.  
- **Visualization via SHAP text plots** highlights the most impactful words.  
- Demonstrated **model transparency** — users can see why specific RFP sections received high or low scores.

---

## 🧠 Technologies Used

| Category | Tools / Libraries |
|-----------|------------------|
| Frameworks | PyTorch, Transformers (HuggingFace) |
| Explainability | SHAP |
| Pretrained Models | `bert-base-multilingual-cased` |
| Utilities | NumPy, Pandas, SciPy, tqdm, Matplotlib |
| Hardware | GPU (CUDA optional for faster fine‑tuning) |

---

## 🧩 Example Output

| Sentence | Most Impactful Phrase | Importance (Log‑Odds Change) |
|-----------|-----------------------|------------------------------|
| “The movie was absolutely amazing, I loved it.” | *absolutely amazing* | +2.31 |
| “I hated the movie, it was really boring.” | *really boring* | −1.87 |
| “The plot was good, but the acting was mediocre.” | *acting was mediocre* | −1.42 |

---

## 📈 Explainability Flow

Input Text → Tokenization → BERT Embeddings → Bi‑LSTM / Classifier
↓
Prediction (Score)
↓
SHAP / Phrase Masking
↓
Highlight Phrases (+/- Impact)


---

## 🚀 Future Enhancements

- Integrate domain‑specific embeddings (BioBERT / ClinicalBERT).  
- Extend to multi‑label scoring for multiple evaluation dimensions (e.g., Technical Fit, Pricing, Compliance).  
- Combine with PDF text extraction and section‑level explainability.

---

## 🧾 Citation

If you reference this project, please cite:

> *A. Abhishek Prithvi Teja*, “RFP Response Scoring using Bi‑LSTM, BERT, and Phrase‑Level Explainability,” 2025.

---
