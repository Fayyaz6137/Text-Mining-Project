import numpy as np, pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.dummy import DummyClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.metrics import f1_score, accuracy_score
from statsmodels.stats.contingency_tables import mcnemar
import matplotlib.pyplot as plt, seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report
from configs.config_logger import print_log, log_calls
from configs.config_paths_and_params import DATA_PROCESSED_DIR, RESULTS_DIR, set_seed, PLOTS_DIR, LABELS


@log_calls()
def refit_and_predict():
    print_log("Refitting And Predicting", 3)

    set_seed()
    tr = pd.read_parquet(DATA_PROCESSED_DIR / "train.parquet")
    te = pd.read_parquet(DATA_PROCESSED_DIR / "test.parquet")

    def save_preds(name, pred):
        pd.DataFrame({"doc_id": te["doc_id"], "pred": pred, "label": te["label"]}) \
            .to_parquet(RESULTS_DIR / f"preds_{name}_test.parquet")

        print_log(f"Prediction File Saved: {RESULTS_DIR / f'preds_{name}_test.parquet'}", 2)

    SPARSE_FINALISTS = {
        "majority": DummyClassifier(strategy="most_frequent"),
        "binary_bow": Pipeline(
            [("vec", CountVectorizer(binary=True, min_df=2)),
             ("clf", LogisticRegression(C=0.5, max_iter=3000))]
        ),
        "tfidf_12_logreg": Pipeline(
            [("vec", TfidfVectorizer(
                min_df=2, ngram_range=(1, 2), sublinear_tf=True,
                max_features=300_000
            )),
             ("clf", LogisticRegression(C=8, max_iter=3000))]
        ),
    }
    for name, model in SPARSE_FINALISTS.items():
        model.fit(tr["text_sparse"], tr["label"])
        save_preds(name, model.predict(te["text_sparse"]))

    # dense finalists
    for name, tag, C in [("glove_idf_logreg", "glove_idf", 1), ("minilm_logreg", "minilm", 1)]:
        model = Pipeline([("scale", StandardScaler()), ("clf", LogisticRegression(C=C, max_iter=5000))])
        model.fit(np.load(DATA_PROCESSED_DIR / f"X_{tag}_train.npy"), tr["label"])
        save_preds(name, model.predict(np.load(DATA_PROCESSED_DIR / f"X_{tag}_test.npy")))


@log_calls()
def scoring():
    print_log("Scoring", 3)

    test = pd.read_parquet(DATA_PROCESSED_DIR / "test.parquet")
    y = test["label"].to_numpy()

    preds = {name: pd.read_parquet(RESULTS_DIR / f"preds_{name}_test.parquet")["pred"].to_numpy()
             for name in ["majority", "binary_bow", "tfidf_12_logreg", "glove_idf_logreg",
                          "minilm_logreg", "distilroberta"]}

    rng = np.random.default_rng(42)

    def bootstrap_ci(y_true, y_pred, n=1000):
        # 95% CI of macro-F1 by resampling test documents with replacement
        idx = rng.integers(0, len(y_true), size=(n, len(y_true)))
        scores = [f1_score(y_true[i], y_pred[i], average="macro") for i in idx]
        return np.percentile(scores, [2.5, 97.5])

    def mcnemar_p(y_true, a, b):
        # Paired test: do models a and b make significantly different numbers of errors?
        ca, cb = (a == y_true), (b == y_true)
        table = [[np.sum(ca & cb), np.sum(ca & ~cb)],
                 [np.sum(~ca & cb), np.sum(~ca & ~cb)]]
        return mcnemar(table, exact=False, correction=True).pvalue

    dups = pd.read_parquet(DATA_PROCESSED_DIR / "test_dup_flags.parquet")["in_train"].to_numpy()
    rows = []
    for name, p in preds.items():
        lo, hi = bootstrap_ci(y, p)
        rows.append(
            dict(
                model=name,
                accuracy=accuracy_score(y, p),
                macro_f1=f1_score(y, p, average="macro"),
                ci_low=lo, ci_high=hi,
                macro_f1_no_dups=f1_score(y[~dups], p[~dups], average="macro"),
                p_vs_binary_bow=mcnemar_p(y, preds["binary_bow"], p) if name != "binary_bow" else np.nan
            )
        )
    res = pd.DataFrame(rows)
    res.to_csv(RESULTS_DIR / "test_results_classification.csv", index=False)

    print_log(f"Classification Test Results Saved: {RESULTS_DIR}/test_results_classification.csv", 2)

    print_log(res.round(4).to_string(index=False), 1)


@log_calls()
def error_analysis():
    print_log("Error Analysis", 3)

    test = pd.read_parquet(DATA_PROCESSED_DIR / "test.parquet")
    y = test["label"].to_numpy()
    p_sparse = pd.read_parquet(RESULTS_DIR / "preds_tfidf_12_logreg_test.parquet")["pred"].to_numpy()
    p_bert = pd.read_parquet(RESULTS_DIR / "preds_distilroberta_test.parquet")["pred"].to_numpy()

    # Per-class report and normalised confusion matrices, side by side
    print(classification_report(y, p_bert, target_names=LABELS, digits=3))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    for ax, (name, p) in zip(axes, [("TF-IDF 1-2g + LogReg", p_sparse), ("DistilRoBERTa", p_bert)]):
        cm = confusion_matrix(y, p, normalize="true")  # rows sum to 1 = recall per class
        sns.heatmap(cm, annot=True, fmt=".2f", cmap="Blues", xticklabels=LABELS, yticklabels=LABELS, ax=ax, cbar=False)
        ax.set(title=name, xlabel="predicted", ylabel="true")
    fig.tight_layout();
    fig.savefig(PLOTS_DIR / "confusion_matrices.png", dpi=200)

    print_log(f"Confusion Matrix Saved: {PLOTS_DIR}/confusion_matrices.png", 2)

    # 2. Buckets of errors -> read 20 examples from each and write down patterns
    test["sparse_ok"], test["bert_ok"] = (p_sparse == y), (p_bert == y)
    test["pred_bert"] = [LABELS[i] for i in p_bert]
    test["gold"] = [LABELS[i] for i in y]
    buckets = {
        "both_wrong": test[~test.sparse_ok & ~test.bert_ok],
        "bert_fixes_sparse": test[~test.sparse_ok & test.bert_ok],
        "sparse_beats_bert": test[test.sparse_ok & ~test.bert_ok],
    }
    for name, df in buckets.items():
        print_log(f"\n=== {name}: {len(df)} documents ===", 1)
        for _, r in df.sample(min(20, len(df)), random_state=0).iterrows():
            print_log(f"[gold={r.gold:8s} bert={r.pred_bert:8s}] {r.text[:160]}", 1)


@log_calls()
def classification_evaluation_main():
    print_log('7.3 CLASSIFICATION - EVALUATION', 4)

    refit_and_predict()
    scoring()
    error_analysis()

    print_log('CLASSIFICATION - EVALUATION DONE', 5)
