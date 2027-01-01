import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from colorama import Fore, Style, init
from configs.config_logger import print_log, log_calls
from configs.config_paths_and_params import DATA_PROCESSED_DIR


@log_calls()
def generate_embeddings_CPU():
    print(f'\n{"─" * 200}')
    print(f'{" " * 55} {Fore.LIGHTGREEN_EX}6. SENTENCE EMBEDDINGS ON CPU ... {Style.RESET_ALL}', )
    print(f'{"─" * 200}\n')

    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")  # 6 layers, 384-dim, 22M params
    print("max_seq_length:", model.max_seq_length)  # 256 subword tokens -> covers AG News

    for s in ["train", "val", "test"]:
        texts = pd.read_parquet(DATA_PROCESSED_DIR / f"{s}.parquet")["text"].tolist()  # P0: RAW text, no preprocessing
        X = model.encode(
            texts, batch_size=256, show_progress_bar=True,
            normalize_embeddings=True,  # unit length -> dot product = cosine similarity
            convert_to_numpy=True,
        )

        np.save(DATA_PROCESSED_DIR / f"X_minilm_{s}.npy", X.astype(np.float32))

        print_log(f"Embedding File Saved {DATA_PROCESSED_DIR} / X_minilm_{s}.npy")

        print_log(s, X.shape)

    print(f'\n {Fore.LIGHTGREEN_EX}✓ SENTENCE EMBEDDINGS DONE {Style.RESET_ALL} {"─" * 20}\n')
