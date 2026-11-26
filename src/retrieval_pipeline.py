from __future__ import annotations
import json
import re
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

NEGATION_RE = re.compile(r'\b(ne|nemoj|nemojte|nije|nisu|bez|nikada|nikad|zabrana|zabranjeno|neovlašteno)\b', re.IGNORECASE)
OBLIGATION_RE = re.compile(r'\b(mora|moraju|obvezno|obavezno|dužan|dužni|potrebno je|nalaže|osigurava|provodi se|odobrava|evidentira)\b', re.IGNORECASE)

def has_negation_signal(text: str) -> bool:
    return bool(NEGATION_RE.search(text or ''))

def has_obligation_signal(text: str) -> bool:
    return bool(OBLIGATION_RE.search(text or ''))

def compute_tfidf_best_scores(activity_texts: list[str], chunk_texts: list[str]) -> np.ndarray:
    if not chunk_texts:
        return np.zeros(len(activity_texts), dtype=np.float32)
    vec = TfidfVectorizer(ngram_range=(1, 2), lowercase=True)
    mat = vec.fit_transform(chunk_texts + activity_texts)
    chunk_mat = mat[:len(chunk_texts)]
    act_mat = mat[len(chunk_texts):]
    sim = cosine_similarity(act_mat, chunk_mat)
    return sim.max(axis=1).astype(np.float32)

def block_top_k(
    activity_vecs: np.ndarray,
    chunk_vecs: np.ndarray,
    top_k: int = 5,
    query_block_size: int = 50,
    document_block_size: int = 500,
) -> tuple[np.ndarray, np.ndarray]:
    # Normalizirani vektori omogućuju da je dot-product jednak kosinusnoj sličnosti
    n_act = activity_vecs.shape[0]
    n_chk = chunk_vecs.shape[0]
    if n_chk == 0:
        return np.zeros((n_act, 0), dtype=np.float32), np.zeros((n_act, 0), dtype=np.int64)

    k = min(top_k, n_chk)
    best_scores = np.full((n_act, k), -1.0, dtype=np.float32)
    best_indices = np.full((n_act, k), -1, dtype=np.int64)

    for q_start in range(0, n_act, query_block_size):
        q_end = min(q_start + query_block_size, n_act)
        q_block = activity_vecs[q_start:q_end]
        cand_scores_list = []
        cand_idx_list = []

        for d_start in range(0, n_chk, document_block_size):
            d_end = min(d_start + document_block_size, n_chk)
            d_block = chunk_vecs[d_start:d_end]
            scores = q_block @ d_block.T
            dk = min(k, scores.shape[1])
            part_idx = np.argpartition(-scores, kth=dk - 1, axis=1)[:, :dk]
            part_scores = np.take_along_axis(scores, part_idx, axis=1)
            cand_scores_list.append(part_scores)
            cand_idx_list.append(part_idx + d_start)
            del scores

        merged_scores = np.hstack(cand_scores_list)
        merged_idx = np.hstack(cand_idx_list)
        order = np.argsort(-merged_scores, axis=1)[:, :k]
        best_scores[q_start:q_end] = np.take_along_axis(merged_scores, order, axis=1)
        best_indices[q_start:q_end] = np.take_along_axis(merged_idx, order, axis=1)

    return best_scores, best_indices

def classify_score(
    score: float,
    matched_text: str,
    covered_th: float = 0.72,
    partial_th: float = 0.58,
    margin: float = 0.03,
) -> tuple[str, bool]:
    # Određujemo osnovni status pokrivenosti te zasebnu zastavicu za ručnu provjeru
    if score >= covered_th:
        status = 'POKRIVENO'
    elif score >= partial_th:
        status = 'DJELOMIČNO'
    else:
        status = 'NEPOKRIVENO'

    near_threshold = (
        abs(score - covered_th) <= margin or abs(score - partial_th) <= margin
    )
    neg_flag = has_negation_signal(matched_text)
    manual_review = bool(near_threshold or neg_flag)
    return status, manual_review

def save_cache_manifest(manifest_path: Path, payload: dict) -> None:
    manifest_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding='utf-8')
