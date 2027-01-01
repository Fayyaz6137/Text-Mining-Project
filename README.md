# 📰 Text Representations for News Classification & Topic Modeling

**Text Mining and Search · Project** — MSc Data Science, Università degli Studi di Milano-Bicocca (2025–27)
Submitted to Prof. Stefano Molari and Prof. Marco Vivani

| Name and surname | Student ID | E-mail |
|---|---|---|
| Fayyaz Hussain Shah | 946912 | f.shah5@campus.unimib.it |
| Hussein Shamas | 946916 | h.shamas@campus.unimib.it |
| Khizar Razzaq | 947854 | k.razzaq@campus.unimib.it |

---

## 📌 Overview

Text mining models never see words, only vectors, so the **choice of text representation decides what a model can learn**. This project measures how much that choice matters for two tasks on **AG News**: 127,600 English news articles (title + description) labelled **World, Sports, Business or Sci/Tech**.

1. **Classification:** sparse representations (binary BoW, TF, TF-IDF 1–2 grams) with linear classifiers, static word embeddings (word2vec trained on AG News, pre-trained GloVe; mean and IDF-weighted), frozen sentence embeddings (MiniLM) and a **fine-tuned DistilRoBERTa**.
2. **Topic modeling:** **LDA** (K chosen by held-out coherence), **NMF** and **BERTopic**, evaluated on coherence, diversity, stability across seeds and agreement with the gold classes.

Every choice is made on a validation split, and the official test set is used **once**.

### Headline results (official test set, 7,600 articles)

| Model | Accuracy | Macro-F1 | 95% CI (bootstrap) | McNemar p vs binary BoW |
|---|---|---|---|---|
| Majority class | 0.250 | 0.100 | 0.097 – 0.103 | ---|
| Binary BoW + LogReg | 0.905 | 0.905 | 0.898 – 0.911 | ---|
| **TF-IDF 1–2 gram + LogReg** | 0.920 | 0.920 | 0.913 – 0.925 | 1.3e-10 |
| GloVe (IDF-weighted) + LogReg | 0.892 | 0.892 | 0.884 – 0.899 | 1.8e-05 |
| MiniLM (frozen) + LogReg | 0.895 | 0.895 | 0.888 – 0.901 | 2.4e-03 |
| **DistilRoBERTa (fine-tuned)** | **0.944** | **0.944** | 0.939 – 0.949 | 7.0e-37 |

| Topic model | K | Test NPMI | Test C_v | Diversity | Stability | NMI | ARI | Outliers |
|---|---|---|---|---|---|---|---|---|
| LDA | 4 | 0.027 | 0.472 | 0.850 | 0.432 | 0.327 | 0.270 | 0% |
| LDA | 16 | 0.073 | 0.570 | 0.705 | 0.380 | 0.355 | 0.204 | 0% |
| BERTopic (auto) | 103 | --- | --- | 0.612 | --- | 0.383 | 0.105 | 33.6% |
| BERTopic (reduced to K=16) | 15 | −0.137 | 0.402 | **0.984** | 0.408 | **0.543** | **0.593** | 33.6% |

- **Classification:** fine-tuning wins clearly. TF-IDF with bigrams beats averaged static embeddings and frozen MiniLM.
- **Topics:** the K sweep picked **K = 16** for LDA (best validation NPMI 0.070). NMF reaches the highest coherence (printed in the log). BERTopic gives the most distinct topics and the best agreement with the gold classes, but leaves about a third of the documents as outliers.
- **Preprocessing ablation:** stop-word removal and lemmatisation barely change classification (validation macro-F1: raw 0.924, light 0.923, heavy 0.925), but they are essential for readable LDA topics.

The full write-up and slides are in `Presentation_and_Report/`.

---

## 🗂 Project Structure

**Notes:**
- `data/`, `results/` and `logs/` are in `.gitignore`: they are **created by the pipeline** and are not in the repository.
- `data/raw/` is filled automatically by the Hugging Face download.

```python
Text-Mining-Project/
│
├── README.md
├── requirements.txt                                
├── main.py                                         #---------------- Starting Point ----------------#
├── .gitignore
│
├── configs/                                        #---------------- Setup ----------------#
│   ├── config_paths_and_params.py                  # paths, SEED=42, LABELS, VAL_FRACTION=0.10, plot style
│   ├── config_logger.py                            # setup_logging, @log_calls, print_log
│   └── config_dirs.py                              # deletes + recreates data/processed and results/
│
├── src/
│   ├── data/                                       #---------------- Data Fetching ----------------#
│   │   ├── load_clean_split.py                     # download AG News, repair encoding artefacts, stratified 90/10 split
│   │   └── exp_data_analysis.py                    # lengths (words, subwords), top words per class, leakage check, Heaps' law
│   │
│   ├── pre_process.py                              #---------------- Pre-Process ----------------#
│   │                                               
│   ├── models_training.py                          #---------------- Models Training ----------------#
│   │                                               
│   ├── sentence_embedding_CPU.py                   #---------------- 6. MiniLM embeddings (CPU, ~30 min) ----------------#
│   ├── sentence_embeddings_GPU.ipynb               #                    same on Colab T4 (~2 min)
│   │
│   ├── classification/                             #---------------- 7. Classification ----------------#
│   │   ├── classification_model_selection.py       
│   │   ├── classification_finetune_distilroberta_GPU.ipynb   
│   │   └── classification_evaluation.py            
│   │
│   └── topic_modeling/                             #---------------- 8. Topic Modeling ----------------#
│       ├── topic_metrics.py                        
│       ├── lda_nmf.py                             
│       ├── topic_modeling_GPU.ipynb                
│       └── topic_evaluation.py                     
│
├── data/                                           #---------------- Data created by the pipeline ----------------#
│   ├── raw/fancyzhx___ag_news/                            # Hugging Face cache (train 120k, test 7.6k)
│   ├── processed/
│   │   ├── train.parquet / val.parquet / test.parquet     # 108,000 / 12,000 / 7,600 rows + text_light, text_sparse
│   │   ├── test_dup_flags.parquet                         
│   │   ├── X_w2v_{mean,idf}_{train,val,test}.npy    
│   │   ├── X_glove_{mean,idf}_{train,val,test}.npy  
│   │   └── X_minilm_{train,val,test}.npy           
│   └── sentence_embeddings_GPU_output/                    # backup copy of the Colab MiniLM files
│
├── results/                                        #---------------- Created by the pipeline ----------------#
│   ├── eda_stats.csv · val_sparse.csv · val_dense.csv · ablation_preprocessing_clf.csv
│   ├── test_results_classification.csv · preds_*_test.parquet
│   ├── distilroberta_val_curve.csv · preds_distilroberta_{val,test}.parquet      ← from Colab
│   ├── lda_k_sweep.csv · topic_results_lda.csv · topics_lda.json
│   ├── topics_bertopic.json · topics_bertopic_seeds.json · bertopic_test_assign_{auto,k16}.npy   ← from Colab
│   ├── topic_results_all.csv · bertopic_topic_label_table.csv
│   ├── models/    (word2vec_agnews.model, lda_dictionary.dict, lda_k4/k16.model, bertopic_auto/, distilroberta checkpoint)
│   └── plots/     (eda_length_hist.png, confusion_matrices.png, bertopic_barchart / hierarchy / intertopic_map .html/.png)
│
├── logs/                                           # one timestamped log per run: every number printed
│
└── Presentation_and_Report/                        #---------------- Presnetation and Report ----------------#
    ├── TMS_Report_946912.pdf
    └── TMS_Presentation_946912.pdf
```

---

## ⚙️ Requirements

| Item | Notes |
|---|---|
| Python | **3.12 or newer**: the code uses f-strings with nested quotes (PEP 701) |
| Disk / RAM | ~3 GB free (GloVe ≈ 376 MB, DistilRoBERTa checkpoint ≈ 1 GB, embeddings ≈ 1 GB); 16 GB RAM recommended |
| Internet | the first run downloads AG News, GloVe, the spaCy model, MiniLM and the DistilRoBERTa tokenizer |
| Google account | Google Drive + Colab with a **T4 GPU** for the fine-tuning and BERTopic notebooks |

---

## 🚀 How to Reproduce

### 1. Set up the environment

```bash
git clone [repository URL]
cd Text-Mining-Project

python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt        # also installs spaCy's en_core_web_sm from its GitHub wheel
```

If the spaCy model fails to install, run `python -m spacy download en_core_web_sm`.

### 2. Understand the run pattern

`main.py` runs all stages in order, but **three steps are faster or only practical on a GPU** and run in Google Colab:

| Step | Local alternative | Colab notebook |
|---|---|---|
| 6. MiniLM sentence embeddings | `sentence_embedding_CPU.py` (runs inside `main.py`, ~30 min) | `src/sentence_embeddings_GPU.ipynb` (~2 min) |
| 7.2 DistilRoBERTa fine-tuning | none | `src/classification/classification_finetune_distilroberta_GPU.ipynb` |
| 8.2 BERTopic | none | `src/topic_modeling/topic_modeling_GPU.ipynb` |

Stage 7.3 needs `preds_distilroberta_test.parquet` and stage 8.3 needs the BERTopic files. So a fresh run goes **local → Colab → local**, commenting stages in or out of `main()` in `main.py`.

> ⚠️ **Stage 1 deletes `data/processed/` and `results/`** (`REMOVE_OLD_DIRS`). Run it only at the very start. If you rerun it later, you must copy the Colab outputs back again.

All notebooks use one Drive folder: **`MyDrive/embeddings_classification_topics_GPU/`** with subfolders `data/processed/`, `models/`, `results/` and `plots/`.

### 3. Run 1: local, stages 1 -- 7.1 (~45–60 min on CPU)

In `main.py`, keep stages **1 to 7.1** and comment out **7.3, 8.1 and 8.3**. Then:

```bash
python main.py
```

| Stage | What it does | Output |
|---|---|---|
| 1 | clean and create the folders | `data/processed/`, `results/{plots,models}/` |
| 2 | download AG News, repair entities (`#39;` → `'`, `#36;` → `$`…), stratified 90/10 train/val split, seed 42 | `train/val/test.parquet` (108,000 / 12,000 / 7,600) |
| 3 | EDA: length, subword length (99th pct = 98 → `max_length=128`), leakage (29 test docs also in train), Heaps' law (β = 0.43) | `eda_stats.csv`, `eda_length_hist.png`, `test_dup_flags.parquet` |
| 4 | three views per document: P0 raw, P1 light, P2 spaCy lemmas without stop words (negations kept) | new columns in the parquet files |
| 5 | train word2vec on train (skip-gram, 300d, 10 epochs), download GloVe-300, build mean / IDF-weighted document vectors | `X_w2v_*`, `X_glove_*`, `word2vec_agnews.model` |
| 6 | MiniLM embeddings on CPU (skip this line if you use Colab) | `X_minilm_*.npy` |
| 7.1 | validation grid search: 3 sparse reps × 3 classifiers, 5 dense reps + LogReg, preprocessing ablation | `val_sparse.csv`, `val_dense.csv`, `ablation_preprocessing_clf.csv` |

### 4. Colab: fine-tuning and BERTopic (T4 GPU)

1. Upload `train.parquet`, `val.parquet`, `test.parquet` and `X_minilm_{train,test}.npy` to `MyDrive/embeddings_classification_topics_GPU/data/processed/`.
2. *(Optional, instead of stage 6)* Run `sentence_embeddings_GPU.ipynb` and copy `X_minilm_*.npy` back to `data/processed/`.
3. Run `classification_finetune_distilroberta_GPU.ipynb`. It uses DistilRoBERTa-base, 3 epochs, lr 2e-5, batch 32 and fp16, and keeps the best epoch by validation macro-F1. Copy these back:
   - `results/preds_distilroberta_{val,test}.parquet` and `results/distilroberta_val_curve.csv` → `results/`
   - `models/distilroberta/` → `results/models/` (optional, only to keep the checkpoint)
4. Run `topic_modeling_GPU.ipynb`. It runs BERTopic on the P2 text with MiniLM embeddings, UMAP(15, 5d, cosine), HDBSCAN(min_cluster_size=150) and `CountVectorizer(min_df=10, max_df=0.4)`. Three versions are fitted: auto, reduced to `K_BEST = 16`, and 3 seeds. Copy these back:
   - `results/topics_bertopic.json`, `topics_bertopic_seeds.json`, `bertopic_test_assign_auto.npy`, `bertopic_test_assign_k16.npy` → `results/`
   - `plots/bertopic_*.html` → `results/plots/`
   - `models/bertopic_auto/` → `results/models/`

`K_BEST = 16` is hard-coded in the notebook and in `topic_evaluation.py`. If your LDA sweep picks a different K, change both.

### 5. Run 2: local, stages 7.3 -- 8.3 (~20–30 min)

In `main.py`, comment out stages **1–7.1** and keep **7.3, 8.1 and 8.3**. Then run `python main.py`.

| Stage | What it does | Output |
|---|---|---|
| 7.3 | refit the finalists on train; test accuracy, macro-F1, bootstrap 95% CI, macro-F1 without duplicates, McNemar vs binary BoW; confusion matrices; 3 error buckets (20 examples each, in the log) | `test_results_classification.csv`, `preds_*_test.parquet`, `confusion_matrices.png` |
| 8.1 | gensim dictionary (no_below 10, no_above 0.4); LDA K-sweep {4…40} on validation NPMI / C_v / perplexity; final LDA for K=4 and K* with 3 seeds; NMF(K*); LDA on the light view (ablation) | `lda_k_sweep.csv`, `topic_results_lda.csv`, `topics_lda.json`, `lda_k*.model` |
| 8.3 | one table for LDA + BERTopic on the same test reference corpus, plus the topic × gold-class table | `topic_results_all.csv`, `bertopic_topic_label_table.csv` |

---

## ✅ Reproducibility notes

- **One seed everywhere:** `SEED = 42` (Python, NumPy, scikit-learn, gensim, PyTorch in the notebooks); topic stability uses seeds 42, 43 and 44.
- **No test leakage:** vectorisers, the IDF, the LDA dictionary and the scalers are fitted on **train only**; model choices use **validation only**; the test set is scored once in stage 7.3 / 8.3.
- **Expected small variations:** GPU fine-tuning (fp16), UMAP/HDBSCAN and multi-worker LDA/word2vec are not bit-for-bit deterministic, so the third decimal can move.
- **Known quirks:**
  - The NPMI for `BERTopic_auto` comes out as `inf` in `topic_results_all.csv`, so it is left blank in the table above. This is most likely a numerical edge case in gensim's coherence over its 103 small topics. Compare BERTopic through the reduced K=16 model.
  - The reduced BERTopic has **15** topics plus the outlier topic −1.
  - The NMF scores are **printed to the log only** (they are not saved to a CSV).

---

## 🛠 Troubleshooting

| Problem | Fix |
|---|---|
| `SyntaxError: f-string: expecting '}'` | Python < 3.12: use Python 3.12+ |
| `FileNotFoundError: preds_distilroberta_test.parquet` | run the fine-tuning notebook and copy its results back (step 4) |
| `FileNotFoundError: topics_bertopic.json` / `bertopic_test_assign_k16.npy` | run the BERTopic notebook and copy its results back |
| `FileNotFoundError: X_minilm_train.npy` | run stage 6 or the GPU embedding notebook, or copy them from `data/sentence_embeddings_GPU_output/` |
| Colab outputs disappeared | stage 1 was run again and deleted `results/` and `data/processed/`: copy them back |
| `OSError: [E050] Can't find model 'en_core_web_sm'` | `python -m spacy download en_core_web_sm` |
| `hdbscan` fails to build on Windows | install Microsoft C++ Build Tools, or `conda install -c conda-forge hdbscan` |
| Slow spaCy preprocessing | lower or raise `n_process` in `preprocess_sparse()` to match your CPU cores |

---

## 📚 Data and key references

- **AG News:** Zhang, Zhao & LeCun (2015), *Character-level Convolutional Networks for Text Classification*; Hugging Face `fancyzhx/ag_news`.
- Mikolov et al. (2013), word2vec · Pennington et al. (2014), GloVe · Reimers & Gurevych (2019), Sentence-BERT · Sanh et al. (2019), DistilBERT / Liu et al. (2019), RoBERTa.
- Blei, Ng & Jordan (2003), LDA · Lee & Seung (1999), NMF · Grootendorst (2022), BERTopic · Dieng et al. (2020), topic diversity · Röder et al. (2015), topic coherence.
