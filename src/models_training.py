import gensim.downloader as api
from gensim.models import Word2Vec
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from configs.config_paths_and_params import (
    DATA_PROCESSED_DIR,
    MODELS_DIR,
    SEED,
    set_seed,
)
from main import Fore, Style, init
from configs.config_logger import log_calls, print_log
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

set_seed()
splits = {s: pd.read_parquet(DATA_PROCESSED_DIR / f"{s}.parquet") for s in
          ["train", "val", "test"]}
toks = {s: df["text_light"].str.split().tolist() for s, df in
        splits.items()}  # P1 tokens


@log_calls()
def set_sparse_reps():
    print(f"\n{Fore.CYAN}", end="")
    print_log("Setting Sparse Represnetations ... ")
    print(Style.RESET_ALL, end="")

    SPARSE_REPS = {
        # Binary BoW: 1 if the term occurs, else 0
        "binary": CountVectorizer(binary=True, min_df=2),

        # Raw term frequency: c(t, d)
        "tf": CountVectorizer(min_df=2),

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


# Train word2vec on training split
@log_calls()
def train_word2vec_model():
    print(f"\n{Fore.CYAN}", end="")
    print_log("Training Word2Vec ... ")
    print(Style.RESET_ALL, end="")

    w2v = Word2Vec(
        sentences=toks["train"],
        vector_size=300,
        window=5,
        min_count=3,
        sg=1,  # 1 = skip-gram (better for rare words), 0 = CBOW (faster)
        negative=10,
        epochs=10,
        workers=4, seed=SEED,
    )

    w2v.save(str(MODELS_DIR / "word2vec_agnews.model"))
    print(f"{Fore.GREEN}✓ ", end="")
    print_log(f"Word2Vec Model saved {MODELS_DIR / "word2vec_agnews.model"} ")
    print(Style.RESET_ALL, end="")

    print_log(f"word2vec vocab: {len(w2v.wv)}")
    print_log(
        f"sanity: {w2v.wv.most_similar("oil", topn=5)}",
    )

    return w2v


# B. Pre-trained GloVe: 6B tokens of Wikipedia + Gigaword newswire, 400k words
@log_calls()
def fetch_glove_pretrained():
    print(f"\n{Fore.CYAN}", end="")
    print_log("Fetching Glove Pretrained ... ")
    print(Style.RESET_ALL, end="")

    return api.load("glove-wiki-gigaword-300")


# IDF weights learned on TRAIN only, on the same P1 tokens
@log_calls()
def idf_weights_on_train(w2v, glove):
    print(f"\n{Fore.CYAN}", end="")
    print_log("IDF Weights Learning ... ")
    print(Style.RESET_ALL, end="")

    idf_vec = TfidfVectorizer(
        tokenizer=str.split,
        preprocessor=None,
        lowercase=False,
        token_pattern=None,
    )
    idf_vec.fit(splits["train"]["text_light"])
    IDF = dict(zip(idf_vec.get_feature_names_out(), idf_vec.idf_))

    def doc_vector(tokens, kv, weighted: bool):
        # Mean (or IDF-weighted mean) of the vectors of in-vocabulary tokens
        vecs, wts = [], []
        for t in tokens:
            if t in kv:  # out-of-vocabulary words are skipped
                vecs.append(kv[t]);
                wts.append(IDF.get(t, 1.0) if weighted else 1.0)
        if not vecs:  # no known word at all -> zero vector
            return np.zeros(kv.vector_size, dtype=np.float32)
        V, w = np.vstack(vecs), np.asarray(wts)[:, None]
        return (V * w).sum(0) / w.sum()

    for src_name, kv in [("w2v", w2v.wv), ("glove", glove)]:
        for weighted in (False, True):
            tag = f"{src_name}_{'idf' if weighted else 'mean'}"
            for s in splits:
                X = np.vstack([doc_vector(t, kv, weighted) for t in toks[s]]).astype(
                    np.float32,
                )
                np.save(DATA_PROCESSED_DIR / f"X_{tag}_{s}.npy", X)
            oov = np.mean([all(t not in kv for t in d) for d in toks["test"]])
            print_log(
                f"{tag}: saved, dim={X.shape[1]}, test docs with no known word: "
                f"{oov:.2%}",
            )


@log_calls()
def models_training_main():
    print(f'\n{"─" * 200}')
    print(f'{" " * 55} {Fore.LIGHTGREEN_EX}5. MODELS TRAINING ... {Style.RESET_ALL}')
    print(f'{"─" * 200}\n')

    set_sparse_reps()
    w2v = train_word2vec_model()
    glove = fetch_glove_pretrained()
    idf_weights_on_train(w2v, glove)

    print(f'\n {Fore.LIGHTGREEN_EX}✓ MODELS TRAINING DONE {Style.RESET_ALL} {"─" * 20}\n')
