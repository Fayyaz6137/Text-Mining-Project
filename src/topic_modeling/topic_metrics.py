import itertools
import numpy as np
from gensim.models import CoherenceModel
from sklearn.metrics import normalized_mutual_info_score, adjusted_rand_score

from configs.config_logger import log_calls


@log_calls()
def coherence(topics, ref_texts, dictionary, measure="c_npmi", topn=10):
    """Mean coherence of a list of topics (each a list of words), computed on a REFERENCE corpus.
    Words missing from the dictionary are dropped (BERTopic may produce a few)."""
    topics = [[w for w in t if w in dictionary.token2id][:topn] for t in topics]
    topics = [t for t in topics if len(t) >= 3]
    cm = CoherenceModel(topics=topics, texts=ref_texts, dictionary=dictionary,
                        coherence=measure, topn=topn, processes=1)
    return cm.get_coherence(), cm.get_coherence_per_topic()

@log_calls()
def diversity(topics, topk=25):
    """Share of unique words among the top-k words of all topics (Dieng et al. 2020). 1 = no overlap."""
    words = [w for t in topics for w in t[:topk]]
    return len(set(words)) / len(words)

@log_calls()
def stability(topics_a, topics_b, topn=10):
    """Average best-match Jaccard overlap between the topics of two runs (different seeds)."""
    sets_a = [set(t[:topn]) for t in topics_a]
    sets_b = [set(t[:topn]) for t in topics_b]
    return float(np.mean([max(len(a & b) / len(a | b) for b in sets_b) for a in sets_a]))

@log_calls()
def external(gold_labels, assigned_topics):
    """Agreement between dominant topic and gold category, treated as a clustering."""
    return dict(nmi=normalized_mutual_info_score(gold_labels, assigned_topics),
                ari=adjusted_rand_score(gold_labels, assigned_topics))