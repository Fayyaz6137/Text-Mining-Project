import numpy as np, pandas as pd, json
from gensim.corpora import Dictionary
from gensim.models import LdaMulticore
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import NMF
from configs.config_logger import print_log, log_calls
from configs.config_paths_and_params import DATA_PROCESSED_DIR, RESULTS_DIR, MODELS_DIR, SEED
from src.topic_modeling.topic_metrics import coherence, diversity, external, stability

tr = va = te = texts = dictionary = bow = None


@log_calls()
def build_dictionary_and_bag_of_word():
    print_log("Building Dictionary and Bag of Words", 3)

    global tr, va, te, texts, dictionary, bow
    tr = pd.read_parquet(DATA_PROCESSED_DIR / "train.parquet")
    va = pd.read_parquet(DATA_PROCESSED_DIR / "val.parquet")
    te = pd.read_parquet(DATA_PROCESSED_DIR / "test.parquet")
    texts = {s: df["text_sparse"].str.split().tolist() for s, df in [("train", tr), ("val", va), ("test", te)]}

    dictionary = Dictionary(texts["train"])  # vocabulary learned on TRAIN only
    dictionary.filter_extremes(
        no_below=10,  # drop words in < 10 docs (noise, typos)
        no_above=0.4,  # drop words in > 40% of docs (no topical signal)
        keep_n=50_000
    )
    dictionary.save(str(MODELS_DIR / "lda_dictionary.dict"))

    print_log(f"LDA Dictionary Saved: {str(MODELS_DIR / 'lda_dictionary.dict')}", 2)

    bow = {s: [dictionary.doc2bow(t) for t in texts[s]] for s in texts}

    print_log(
        f"vocabulary: {len(dictionary)} | "
        f"empty train docs after filtering:{sum(len(b) == 0 for b in bow['train'])}", 1
    )


@log_calls()
def train_lda(k, seed=SEED):
    print_log("Training LDA", 3)
    return LdaMulticore(
        corpus=bow["train"], id2word=dictionary, num_topics=k,
        passes=5,
        chunksize=4000,
        alpha="symmetric",
        eta="auto",
        workers=3, random_state=seed
    )


@log_calls()
def lda_topics(model, topn=25):
    print_log("Returning LDA Topic", 3)

    return [[w for w, _ in model.show_topic(k, topn=topn)] for k in range(model.num_topics)]


@log_calls()
def k_sweep():
    print_log("Choosing K with Held-out Coherence", 3)

    sweep = []
    for k in [4, 8, 12, 16, 20, 30, 40]:
        lda = train_lda(k)
        tops = lda_topics(lda)
        npmi, _ = coherence(tops, texts["val"], dictionary, "c_npmi")
        cv, _ = coherence(tops, texts["val"], dictionary, "c_v")
        perp = lda.log_perplexity(bow["val"])
        sweep.append(dict(K=k, val_npmi=npmi, val_cv=cv, diversity=diversity(tops), val_log_perplexity=perp))
        print_log(sweep[-1], 1)
    pd.DataFrame(sweep).to_csv(RESULTS_DIR / "lda_k_sweep.csv", index=False)

    print_log(f"LDA K-Sweep File Saved: {RESULTS_DIR}/lda_k_sweep.csv", 2)

    return sweep


@log_calls()
def final_runs(sweep):
    K_BEST = int(pd.DataFrame(sweep).sort_values("val_npmi", ascending=False).iloc[0]["K"])
    results, all_topics = [], {}

    for k in sorted({4, K_BEST}):
        runs = [train_lda(k, seed=s) for s in (42, 43, 44)]
        tops = [lda_topics(m) for m in runs]
        m = runs[0]
        m.save(str(MODELS_DIR / f"lda_k{k}.model"))

        print_log(f"Model lda_k{k}.model Saved: {MODELS_DIR}/lda_k{k}.model", 2)

        # dominant topic for each TEST document (inference with the trained model)
        dom = [max(m.get_document_topics(b, minimum_probability=0.0), key=lambda x: x[1])[0]
               for b in bow["test"]]
        npmi, per_topic = coherence(tops[0], texts["test"], dictionary, "c_npmi")
        cv, _ = coherence(tops[0], texts["test"], dictionary, "c_v")
        results.append(
            dict(
                model="LDA", K=k, test_npmi=npmi, test_cv=cv, diversity=diversity(tops[0]),
                stability=np.mean([stability(tops[0], tops[1]), stability(tops[0], tops[2])]),
                **external(te["label"], dom), outlier_share=0.0
            )
        )
        all_topics[f"LDA_k{k}"] = tops[0]

    pd.DataFrame(results).to_csv(RESULTS_DIR / "topic_results_lda.csv", index=False)
    print_log(f"LDA Topic Results Saved: {RESULTS_DIR}/topic_results_lda.csv", 2)

    json.dump(all_topics, open(RESULTS_DIR / "topics_lda.json", "w"), indent=1)
    print_log(f"LDA Topic JSON Saved: {RESULTS_DIR}/topics_lda.json", 2)

    for i, t in enumerate(all_topics[f"LDA_k{K_BEST}"]):
        print(f"topic {i:2d}:", " ".join(t[:10]))
        print_log(f"topic {i:2d}: {' '.join(t[:10])}", 1)

    return K_BEST

@log_calls()
def nmf_ablation(K_BEST):
    print_log("NMF and Ablation", 3)


    tfv = TfidfVectorizer(min_df=10, max_df=0.4, max_features=50_000)
    Xtr = tfv.fit_transform(tr["text_sparse"])  # fit on TRAIN
    nmf = NMF(n_components=K_BEST, init="nndsvda", max_iter=400, random_state=SEED).fit(Xtr)
    vocab = tfv.get_feature_names_out()
    nmf_topics = [[vocab[i] for i in comp.argsort()[::-1][:25]] for comp in nmf.components_]
    dom_nmf = nmf.transform(tfv.transform(te["text_sparse"])).argmax(1)  # dominant topic, test docs
    npmi, _ = coherence(nmf_topics, texts["test"], dictionary, "c_npmi")
    cv, _ = coherence(nmf_topics, texts["test"], dictionary, "c_v")

    print_log(
        f"NMF: {dict
            (K=K_BEST, test_npmi=npmi, test_cv=cv, diversity=diversity(nmf_topics), 
            **external(te['label'], dom_nmf))}",
        1
    )

    # ABLATION: LDA on the LIGHT view (stop words kept, no lemmas) -> look at the topic words
    light = tr["text_light"].str.split().tolist()
    d_light = Dictionary(light);
    d_light.filter_extremes(no_below=10, no_above=1.0, keep_n=50_000)
    lda_light = LdaMulticore(
        [d_light.doc2bow(t) for t in light], id2word=d_light,
        num_topics=K_BEST, passes=5, workers=3, random_state=SEED
    )

    for k in range(5):
        print_log(
            f"Light-view topic {k}: {' '.join(w for w, _ in lda_light.show_topic(k, 10))}",
            1
        )



@log_calls()
def ldf_nmf_main():
    print_log('8.1 TOPIC MODELING - LDF AND NMF', 4)

    build_dictionary_and_bag_of_word()
    sweep = k_sweep()
    K_BEST = final_runs(sweep)
    nmf_ablation(K_BEST)

    print_log('TOPIC MODELING - LDF AND NMF DONE', 5)
