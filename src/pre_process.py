import re
import spacy
import time
import pandas as pd
from configs.config_paths_and_params import DATA_PROCESSED_DIR
from configs.config_logger import log_calls, print_log
from main import Fore, Style, init

# P1: light
TOKEN_RE = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")  # words, numbers, clitics like 's


def tokenize_light(text: str) -> list[str]:
    """Lowercase + word tokenization. No stop-word removal, no lemmatization:
    word2vec needs the full context window, GloVe needs real surface forms."""
    return TOKEN_RE.findall(text.lower())


# heavy (spaCy)
# parser and NER are disabled: we only need the tagger + lemmatizer (for faster))
nlp = spacy.load("en_core_web_sm", disable=["parser", "ner"])
KEEP = {"not", "no", "nor", "never"}  # negations carry meaning (Lecture 3, Q3)
STOP = nlp.Defaults.stop_words - KEEP  # spaCy's English list (~326 words) minus


# negations


@log_calls()
def preprocess_sparse(texts, batch_size=1000, n_process=2) -> list[str]:
    print(f"\n{Fore.CYAN}", end="")
    print_log("Tokenizing Heavily ... ")
    print(Style.RESET_ALL, end="")

    """Heavy pipeline for bag-of-words models.
    For each token: keep alphabetic tokens of length > 1, drop stop words,
    replace by lowercase lemma. Returns one space-joined string per document."""
    out = []
    for doc in nlp.pipe(texts, batch_size=batch_size, n_process=n_process):
        lemmas = [t.lemma_.lower() for t in doc
                  if t.is_alpha  # drops numbers, punctuation, "$85"
                  and len(t) > 1
                  and t.lower_ not in STOP]
        out.append(" ".join(lemmas))
    return out


@log_calls()
def pre_processing():
    print(f'\n{"─" * 200}')
    print(f'{" " * 55} {Fore.LIGHTGREEN_EX}4. PRE PROCESSING ... {Style.RESET_ALL}')
    print(f'{"─" * 200}\n')

    print(f"\n{Fore.CYAN}", end="")
    print_log("Tokenizing Lightly ... ")
    print(Style.RESET_ALL, end="")

    for split in ["train", "val", "test"]:
        df = pd.read_parquet(DATA_PROCESSED_DIR / f"{split}.parquet")
        t0 = time.time()
        df["text_light"] = df["text"].map(lambda t: " ".join(tokenize_light(t)))
        df["text_sparse"] = preprocess_sparse(df["text"].tolist())
        df.to_parquet(
            DATA_PROCESSED_DIR / f"{split}.parquet"
        )  # overwrite with the new columns

        print_log(f"{split}: {len(df):,} docs in {time.time() - t0:.0f}s")

    # Show one document in all three views
    ex = pd.read_parquet(DATA_PROCESSED_DIR / "train.parquet").iloc[0]

    print_log(f"P0: {ex['text'][:150]}")
    print_log(f"P1: {ex["text_light"][:150]}")
    print_log(f"P2: {ex["text_sparse"][:150]}")

    print(f'\n {Fore.LIGHTGREEN_EX}✓ PRE PROCESSING DONE {Style.RESET_ALL} {"─" * 20}\n')
