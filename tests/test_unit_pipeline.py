from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pytest

SRC_PATH = Path(__file__).resolve().parents[1] / "src"
if str(SRC_PATH) not in sys.path:
    sys.path.insert(0, str(SRC_PATH))

from ingest_chunk import normalize_text, chunk_words
from retrieval_pipeline import block_top_k, classify_score, compute_tfidf_best_scores


def test_normalize_preserves_negations_numbers_and_deadlines():
    raw = "Pristup   se   NE   odobrava bez pisanog zahtjeva u roku od 5 radnih dana (čl. 12)."
    norm = normalize_text(raw)
    assert "NE" in norm
    assert "bez" in norm
    assert "5 radnih dana" in norm
    assert "12" in norm
    assert "  " not in norm


def test_chunk_words_overlap_and_min_words():
    words = [f"rijec{i}" for i in range(250)]
    text = " ".join(words)
    chunks = list(chunk_words(text, size=140, overlap=30, min_words=25))
    assert len(chunks) == 3
    c1_words = chunks[0].split()
    c2_words = chunks[1].split()
    assert len(c1_words) == 140
    # Zadnjih 30 riječi prvog segmenta mora odgovarati prvih 30 riječi drugog segmenta
    assert c1_words[-30:] == c2_words[:30]
    # Prekratak tekst ispod min_words se ne emitira
    short_chunks = list(chunk_words("kratki tekst od pet rijeci", size=140, overlap=30, min_words=25))
    assert short_chunks == []


def test_block_top_k_matches_full_matrix():
    rng = np.random.default_rng(42)
    act = rng.normal(size=(37, 64)).astype(np.float32)
    chk = rng.normal(size=(123, 64)).astype(np.float32)
    act /= np.linalg.norm(act, axis=1, keepdims=True)
    chk /= np.linalg.norm(chk, axis=1, keepdims=True)

    b_scores, b_idx = block_top_k(act, chk, top_k=5, query_block_size=10, document_block_size=30)
    full_sim = act @ chk.T
    expected_idx = np.argsort(-full_sim, axis=1)[:, :5]
    expected_scores = np.take_along_axis(full_sim, expected_idx, axis=1)

    assert b_scores.shape == (37, 5)
    assert np.allclose(b_scores, expected_scores, atol=1e-5)
    assert np.array_equal(b_idx, expected_idx)


def test_classify_score_thresholds_and_manual_review():
    st1, mr1 = classify_score(0.78, "Voditelj sigurnosti provodi godišnju reviziju.", covered_th=0.70, partial_th=0.58)
    assert st1 == "POKRIVENO"
    assert mr1 is False

    # Blizu praga (0.70 +- 0.03) -> ručna provjera
    st2, mr2 = classify_score(0.71, "Voditelj sigurnosti provodi godišnju reviziju.", covered_th=0.70, partial_th=0.58)
    assert st2 == "POKRIVENO"
    assert mr2 is True

    # Negacija u tekstu -> obvezna ručna provjera
    st3, mr3 = classify_score(0.80, "Organizacija ne provodi formalnu procjenu rizika.", covered_th=0.70, partial_th=0.58)
    assert st3 == "POKRIVENO"
    assert mr3 is True

    st4, mr4 = classify_score(0.62, "Opis općeg okvira upravljanja.", covered_th=0.70, partial_th=0.58)
    assert st4 == "DJELOMIČNO"
    assert mr4 is False

    st5, mr5 = classify_score(0.41, "Nepovezani odlomak.", covered_th=0.70, partial_th=0.58)
    assert st5 == "NEPOKRIVENO"
    assert mr5 is False


def test_tfidf_baseline_returns_valid_range():
    acts = ["Upravljanje incidentima i sigurnosnim događajima"]
    chks = ["Proces upravljanja sigurnosnim incidentima definira prijavu i eskalaciju.", "Pravilnik o godišnjim odmorima."]
    scores = compute_tfidf_best_scores(acts, chks)
    assert scores.shape == (1,)
    assert 0.0 <= float(scores[0]) <= 1.0
