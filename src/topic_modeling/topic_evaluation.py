import json, numpy as np, pandas as pd
from gensim.corpora import Dictionary
from src.topic_modeling.topic_metrics import coherence, diversity, stability, external
from configs.config_logger import print_log, log_calls
from configs.config_paths_and_params import DATA_PROCESSED_DIR, RESULTS_DIR, MODELS_DIR


@log_calls()
def topic_evaluate():
    print_log("Topic Evaluation", 3)

    te = pd.read_parquet(DATA_PROCESSED_DIR / "test.parquet")
    ref = te["text_sparse"].str.split().tolist()  # SAME reference corpus as LDA
    dictionary = Dictionary.load(str(MODELS_DIR / "lda_dictionary.dict"))
    K = 16  # your K_BEST
    bt = json.load(open(RESULTS_DIR / "topics_bertopic.json"))
    seeds = json.load(open(RESULTS_DIR / "topics_bertopic_seeds.json"))

    rows = []
    for name, assign_file in [("BERTopic_auto", "bertopic_test_assign_auto.npy"),
                              (f"BERTopic_k{K}", f"bertopic_test_assign_k{K}.npy")]:
        tops = bt[name]
        a = np.load(RESULTS_DIR / assign_file)
        mask = a != -1  # exclude outliers for external metrics
        rows.append(
            dict(
                model=name, K=len(tops),
                test_npmi=coherence(tops, ref, dictionary, "c_npmi")[0],
                test_cv=coherence(tops, ref, dictionary, "c_v")[0],
                diversity=diversity(tops),
                stability=np.mean([stability(seeds[0], seeds[1]), stability(seeds[0], seeds[2])])
                if name.endswith(f"k{K}") else np.nan,
                **external(te["label"][mask], a[mask]),
                outlier_share=1 - mask.mean()
            )
        )

    table = pd.concat([pd.read_csv(RESULTS_DIR / "topic_results_lda.csv"), pd.DataFrame(rows)])
    table.to_csv(RESULTS_DIR / "topic_results_all.csv", index=False)
    print_log(table.round(3).to_string(index=False),1)

    a = np.load(RESULTS_DIR / f"bertopic_test_assign_k{K}.npy")
    ct = pd.crosstab(
        pd.Series(a, name="topic"), te["label"].map(
            dict(
                enumerate(
                    ["World", "Sports", "Business", "Sci/Tech"]
                )
            )
        ).rename("gold"), normalize="index"
    )
    ct.round(2).to_csv(RESULTS_DIR / "bertopic_topic_label_table.csv")

    print_log(f"Bertopic Topic Label Table Saved: {str(RESULTS_DIR / "bertopic_topic_label_table.csv")}", 2)


@log_calls()
def topic_evaluation_main():
    print_log('8.3 TOPIC MODELING - EVALUATION', 4)

    topic_evaluate()

    print_log('TOPIC MODELING - EVALUATION DONE', 5)
