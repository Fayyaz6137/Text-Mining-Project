import time
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import GridSearchCV, PredefinedSplit
from sklearn.metrics import f1_score, accuracy_score
from configs.config_logger import log_calls, print_log
from configs.config_paths_and_params import DATA_PROCESSED_DIR, RESULTS_DIR, SEED, set_seed
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.preprocessing import StandardScaler

set_seed()
train = pd.read_parquet(DATA_PROCESSED_DIR / "train.parquet")
val = pd.read_parquet(DATA_PROCESSED_DIR / "val.parquet")
COL = "text_sparse"  # P2 view


@log_calls()
def sparse_model_with_validation_grid_search():
    print_log("Sparse Model With Validation Grid Search", 3)

    SPARSE_REPS = {
        # Binary BoW: 1 if the term occurs, else 0
        "binary": CountVectorizer(binary=True, min_df=2),
        # Raw term frequency: c(t, d)

        # TF-IDF, unigrams. sublinear_tf -> 1 + ln(count)
        "tfidf": TfidfVectorizer(min_df=2, sublinear_tf=True),

        # TF-IDF with uni + bigrams: captures "stock market", "oil price"
        "tfidf_12": TfidfVectorizer(
            min_df=2,
            ngram_range=(1, 2),
            sublinear_tf=True,
            max_features=300_000,
        ),
    }

    # Concatenate train+val and tell GridSearchCV which rows are which:
    #   -1 = always in training, 0 = the single validation fold
    X = pd.concat([train[COL], val[COL]]).tolist()
    y = np.concatenate([train["label"], val["label"]])
    cv = PredefinedSplit([-1] * len(train) + [0] * len(val))

    CLASSIFIERS = {
        "mnb": (MultinomialNB(), {"clf__alpha": [0.01, 0.1, 0.5, 1.0]}),
        "logreg": (LogisticRegression(max_iter=3000), {"clf__C": [0.5, 2, 8, 32]}),
        "linsvm": (LinearSVC(), {"clf__C": [0.05, 0.2, 0.5, 1.0]}),
    }

    rows = []
    dummy = DummyClassifier(strategy="most_frequent").fit(train[COL], train["label"])
    p = dummy.predict(val[COL])
    rows.append(
        dict(
            family="none",
            rep="—",
            clf="majority",
            params="—",
            val_acc=accuracy_score(val.label, p),
            val_macro_f1=f1_score(val.label, p, average="macro"),
        ),
    )

    for rep_name, vec in SPARSE_REPS.items():
        for clf_name, (clf, grid) in CLASSIFIERS.items():
            pipe = Pipeline([("vec", clone(vec)), ("clf", clone(clf))])  # vec is fitted on TRAIN rows only
            t0 = time.time()
            gs = GridSearchCV(
                pipe,
                grid,
                cv=cv,
                scoring="f1_macro",
                n_jobs=-1,
                refit=False
            ).fit(X, y)
            best = gs.cv_results_["mean_test_score"].argmax()
            rows.append(
                dict(
                    family="sparse",
                    rep=rep_name,
                    clf=clf_name,
                    params=str(gs.best_params_),
                    val_macro_f1=gs.best_score_,
                    secs=round(time.time() - t0),
                ),
            )
            print_log(f"{rep_name:9s} {clf_name:7s} {gs.best_params_} val macro-F1 = {gs.best_score_:.4f}", 1)

    pd.DataFrame(rows).to_csv(RESULTS_DIR / "val_sparse.csv", index=False)

    print_log(f"Sparse Model Values Saved {RESULTS_DIR / "val_sparse.csv"} ", 2)


@log_calls()
def dense_features_and_logistic_regression():
    print_log("Dense Model With Logistic Regression", 3)

    dense_rows = []
    FEATURES = {
        "w2v_mean": "static", "w2v_idf": "static", "glove_mean": "static",
        "glove_idf": "static", "minilm": "contextual (frozen)",
    }

    for tag, family in FEATURES.items():
        Xtr = np.load(DATA_PROCESSED_DIR / f"X_{tag}_train.npy")
        Xva = np.load(DATA_PROCESSED_DIR / f"X_{tag}_val.npy")
        best = None
        for C in [0.1, 1, 10]:
            model = Pipeline(
                [
                    ("scale", StandardScaler()),  # fitted on train only
                    ("clf", LogisticRegression(C=C, max_iter=5000)),
                ]
            )
            model.fit(Xtr, train["label"])
            f1 = f1_score(val["label"], model.predict(Xva), average="macro")
            if best is None or f1 > best[1]:
                best = (C, f1)
        dense_rows.append(
            dict(
                family=family,
                rep=tag,
                clf="logreg",
                params=f"C={best[0]}",
                val_macro_f1=best[1]
            )
        )
        print_log(f"{tag:11s} best C={best[0]:<4} val macro-F1 = {best[1]:.4f}", 1)

    pd.DataFrame(dense_rows).to_csv(RESULTS_DIR / "val_dense.csv", index=False)

    print_log(f"Dense Model Values Saved {RESULTS_DIR / "val_dense.csv"} ", 2)


@log_calls()
def preprocessing_ablation():
    print_log("Preprocessing Ablation", 3)

    ablation = []
    for col in ["text", "text_light", "text_sparse"]:  # P0, P1, P2
        pipe = Pipeline(
            [("vec", TfidfVectorizer(min_df=2, ngram_range=(1, 2), sublinear_tf=True, max_features=300_000)),
             ("clf", LogisticRegression(C=8, max_iter=3000))]
        )  # use your best C
        pipe.fit(train[col], train["label"])
        p = pipe.predict(val[col])
        ablation.append(
            dict(
                view=col, n_features=len(pipe["vec"].vocabulary_),
                val_macro_f1=f1_score(val["label"], p, average="macro")
            )
        )

    pd.DataFrame(ablation).to_csv(RESULTS_DIR / "ablation_preprocessing_clf.csv", index=False)

    print_log(f"Preprocessing Ablation Values Saved {RESULTS_DIR / "ablation_preprocessing_clf.csv"} ", 2)

    print_log(pd.DataFrame(ablation), 1)


@log_calls()
def model_selection_main():
    print_log('7.1. CLASSIFICATION - MODEL SELECTION', 4)

    sparse_model_with_validation_grid_search()
    dense_features_and_logistic_regression()
    preprocessing_ablation()

    print_log('CLASSIFICATION - MODEL SELECTION DONE', 5)
