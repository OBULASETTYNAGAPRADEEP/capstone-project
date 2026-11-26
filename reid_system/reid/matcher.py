"""
reid/matcher.py
-----------------
Gallery/query re-identification matching.

Standard person/object re-ID evaluation protocol:
  - GALLERY: a bank of embeddings, one (or more) per known identity,
             e.g. crops of each person/object seen earlier on campus CCTV.
  - QUERY:   a new embedding (a crop seen just now on a possibly
             different camera) that we want to match back to a gallery
             identity, e.g. "is this the same person who walked past
             Camera 3 ten minutes ago?"

For each query we rank every gallery entry by cosine similarity and
check whether the correct identity appears in the top-K -- that's
Recall@K. mAP additionally rewards ranking *all* correct gallery matches
near the top, not just the first one.
"""

import numpy as np


def cosine_similarity_matrix(query_embs, gallery_embs):
    """query_embs: (Nq, D), gallery_embs: (Ng, D) -- both should be L2-normalized."""
    return query_embs @ gallery_embs.T


def rank_gallery(query_emb, gallery_embs, gallery_ids):
    sims = gallery_embs @ query_emb
    order = np.argsort(-sims)
    return [(gallery_ids[i], float(sims[i])) for i in order]


def recall_at_k(query_embs, query_ids, gallery_embs, gallery_ids, k_values=(1, 3, 5, 10)):
    """
    Recall@K: fraction of queries whose correct identity appears
    somewhere in the top-K ranked gallery results.
    """
    sims = cosine_similarity_matrix(query_embs, gallery_embs)
    gallery_ids = np.array(gallery_ids)
    results = {}
    for k in k_values:
        k_eff = min(k, gallery_embs.shape[0])
        hits = 0
        for qi in range(sims.shape[0]):
            top_k_idx = np.argsort(-sims[qi])[:k_eff]
            if query_ids[qi] in gallery_ids[top_k_idx]:
                hits += 1
        results[k] = hits / sims.shape[0] if sims.shape[0] else 0.0
    return results


def mean_average_precision_reid(query_embs, query_ids, gallery_embs, gallery_ids):
    """
    Standard re-ID mAP: for each query, average precision over the full
    ranked gallery list (rewards *all* correct matches ranking high, not
    just whether one appears in the top-K).
    """
    sims = cosine_similarity_matrix(query_embs, gallery_embs)
    gallery_ids = np.array(gallery_ids)
    aps = []
    for qi in range(sims.shape[0]):
        order = np.argsort(-sims[qi])
        ranked_ids = gallery_ids[order]
        correct = ranked_ids == query_ids[qi]
        if correct.sum() == 0:
            continue
        cum_hits = np.cumsum(correct)
        precisions_at_hits = cum_hits[correct] / (np.nonzero(correct)[0] + 1)
        aps.append(precisions_at_hits.mean())
    return float(np.mean(aps)) if aps else 0.0
