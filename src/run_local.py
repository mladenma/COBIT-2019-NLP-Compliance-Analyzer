from __future__ import annotations
import argparse
import json
import os
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path

# Osiguravamo offline rad prije uvoza HuggingFace/Transformers biblioteka
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import numpy as np
import pandas as pd
import torch
import yaml
from sentence_transformers import SentenceTransformer

from cobit_loader import audit_workbook_structure, compute_file_sha256, load_activities
from ingest_chunk import process_documents_folder
from retrieval_pipeline import (
    block_top_k,
    classify_score,
    compute_tfidf_best_scores,
    has_negation_signal,
    has_obligation_signal,
    save_cache_manifest,
)

def resolve_company_dir(root: Path, name: str) -> Path:
    nested = root / "input_docs" / name
    flat = root / f"input_docs_{name}"
    if nested.exists():
        return nested
    if flat.exists():
        return flat
    return nested

def main() -> None:
    parser = argparse.ArgumentParser(description="Offline COBIT 2019 NLP analiza")
    parser.add_argument("--company", type=str, required=True, help="Naziv mape skupa (npr. demo, company_1, company_2)")
    parser.add_argument("--root", type=str, default=None, help="Korijenska mapa projekta (zadano: roditelj mape project)")
    args = parser.parse_args()

    project_dir = Path(__file__).resolve().parents[1]
    root_dir = Path(args.root).resolve() if args.root else project_dir.parent

    cfg_path = project_dir / "config" / "config.yaml"
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))

    torch.set_num_threads(int(cfg["runtime"].get("torch_num_threads", 2)))
    batch_size = int(cfg["runtime"].get("batch_size", 4))
    q_block = int(cfg["retrieval"].get("query_block_size", 25))
    d_block = int(cfg["retrieval"].get("document_block_size", 250))
    top_k = int(cfg["retrieval"].get("top_k", 5))
    covered_th = float(cfg["classification"]["covered_threshold"])
    partial_th = float(cfg["classification"]["partial_threshold"])
    margin = float(cfg["classification"].get("manual_review_margin", 0.03))
    c_size = int(cfg["segmentation"]["chunk_size_words"])
    c_over = int(cfg["segmentation"]["overlap_words"])
    c_min = int(cfg["segmentation"]["min_words"])

    run_id = f"{args.company}_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
    start_ts = datetime.now(timezone.utc).isoformat()

    cobit_path = root_dir / "COBIT_2019.xlsx"
    if not cobit_path.exists():
        raise FileNotFoundError(f"Nedostaje COBIT_2019.xlsx na putanji: {cobit_path}")

    comp_dir = resolve_company_dir(root_dir, args.company)
    if not comp_dir.exists():
        raise FileNotFoundError(f"Nedostaje ulazna mapa dokumenata: {comp_dir}")

    cache_dir = project_dir / "cache" / args.company
    output_dir = project_dir / "output"
    cache_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"[{run_id}] Učitavanje i validacija COBIT_2019.xlsx...")
    cobit_sha256 = compute_file_sha256(cobit_path)
    audit_workbook_structure(cobit_path)
    activities_df = load_activities(cobit_path)

    print(f"[{run_id}] Ekstrakcija i segmentacija dokumenata iz {comp_dir}...")
    chunks, file_summaries, issues = process_documents_folder(
        comp_dir, chunk_size=c_size, overlap=c_over, min_words=c_min
    )
    chunks_df = pd.DataFrame(chunks)

    model_dir = project_dir / cfg["project"]["local_model_rel_dir"]
    print(f"[{run_id}] Učitavanje lokalnog modela iz {model_dir}...")
    local_model = SentenceTransformer(str(model_dir), device="cpu", local_files_only=True)

    # Provjera valjanosti lokalnog cachea
    manifest_path = cache_dir / "cache_manifest.json"
    act_emb_path = cache_dir / "activity_embeddings.npy"
    doc_emb_path = cache_dir / "document_embeddings.npy"
    use_cache = False

    if cfg["runtime"].get("cache_embeddings", True) and manifest_path.exists() and act_emb_path.exists():
        old_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if (
            old_manifest.get("cobit_sha256") == cobit_sha256
            and old_manifest.get("model_version") == cfg["project"]["model_id"]
            and old_manifest.get("normalization_version") == cfg["project"]["normalization_version"]
            and old_manifest.get("segmentation") == {"chunk_size_words": c_size, "overlap_words": c_over, "min_words": c_min}
            and old_manifest.get("files") == file_summaries
        ):
            use_cache = True

    act_texts = (activities_df["Practice Name"].astype(str) + ": " + activities_df["Activity"].astype(str)).tolist()

    if use_cache and (doc_emb_path.exists() or chunks_df.empty):
        print(f"[{run_id}] Korištenje postojećih embeddings vektora iz cachea...")
        act_vecs = np.load(act_emb_path)
        doc_vecs = np.load(doc_emb_path) if not chunks_df.empty else np.zeros((0, act_vecs.shape[1]), dtype=np.float32)
    else:
        print(f"[{run_id}] Računanje embeddings vektora (CPU, batch_size={batch_size})...")
        act_vecs = local_model.encode(act_texts, batch_size=batch_size, normalize_embeddings=True, show_progress_bar=True).astype(np.float32)
        np.save(act_emb_path, act_vecs)

        if not chunks_df.empty:
            chunks_df.to_parquet(cache_dir / "document_chunks.parquet", index=False)
            chunk_texts = chunks_df["normalized_text"].tolist()
            doc_vecs = local_model.encode(chunk_texts, batch_size=batch_size, normalize_embeddings=True, show_progress_bar=True).astype(np.float32)
            np.save(doc_emb_path, doc_vecs)
        else:
            doc_vecs = np.zeros((0, act_vecs.shape[1]), dtype=np.float32)

    chunk_texts = chunks_df["normalized_text"].tolist() if not chunks_df.empty else []
    tfidf_scores = compute_tfidf_best_scores(act_texts, chunk_texts)

    print(f"[{run_id}] Blokovski Top-{top_k} retrieval i klasifikacija...")
    top_scores, top_indices = block_top_k(
        act_vecs, doc_vecs, top_k=top_k, query_block_size=q_block, document_block_size=d_block
    )

    results_rows, topk_rows = [], []
    model_ver = "paraphrase-multilingual-MiniLM-L12-v2"

    for i, act_row in activities_df.iterrows():
        row_scores = top_scores[i] if top_scores.shape[1] > 0 else np.array([])
        row_idxs = top_indices[i] if top_indices.shape[1] > 0 else np.array([], dtype=int)
        valid_pairs = [(float(s), int(idx)) for s, idx in zip(row_scores, row_idxs) if idx >= 0]

        for rank_pos, (sc, c_idx) in enumerate(valid_pairs, start=1):
            c_rec = chunks[c_idx]
            topk_rows.append({
                "Run ID": run_id,
                "Activity Row ID": act_row["Activity Row ID"],
                "Practice ID": act_row["Practice ID"],
                "Rank": rank_pos,
                "Similarity Score": round(sc, 6),
                "Source File": c_rec["source_file"],
                "Location": c_rec["location"],
                "Matched Text": c_rec["original_text"],
            })

        if valid_pairs:
            best_sc, best_c_idx = valid_pairs[0]
            second_sc = valid_pairs[1][0] if len(valid_pairs) > 1 else 0.0
            best_rec = chunks[best_c_idx]
            matched_file, matched_loc, matched_txt = best_rec["source_file"], best_rec["location"], best_rec["original_text"]
        else:
            best_sc, second_sc = 0.0, 0.0
            matched_file, matched_loc, matched_txt = "", "", ""

        status, manual_rev = classify_score(best_sc, matched_txt, covered_th=covered_th, partial_th=partial_th, margin=margin)
        results_rows.append({
            "Run ID": run_id,
            "Activity Row ID": act_row["Activity Row ID"],
            "Area": act_row["Area"],
            "Domain": act_row["Domain"],
            "Objective ID": act_row["Objective ID"],
            "Objective": act_row["Objective"],
            "Practice ID": act_row["Practice ID"],
            "Practice Name": act_row["Practice Name"],
            "Activity": act_row["Activity"],
            "Best Similarity Score": round(best_sc, 6),
            "Coverage Status": status,
            "Matched Source File": matched_file,
            "Matched Location": matched_loc,
            "Matched Text": matched_txt,
            "Second Best Score": round(second_sc, 6),
            "Score Gap": round(best_sc - second_sc, 6),
            "TFIDF Score": round(float(tfidf_scores[i]), 6),
            "Semantic Score": round(best_sc, 6),
            "Obligation Signal": has_obligation_signal(matched_txt),
            "Negation Flag": has_negation_signal(matched_txt),
            "Manual Review": manual_rev,
            "Model Version": model_ver,
        })

    res_df = pd.DataFrame(results_rows)
    topk_df = pd.DataFrame(topk_rows)

    def build_summary(group_cols: list[str]) -> pd.DataFrame:
        g = res_df.groupby(group_cols, dropna=False).agg(
            Activity_Count=("Activity Row ID", "count"),
            Covered=("Coverage Status", lambda s: int((s == "POKRIVENO").sum())),
            Partial=("Coverage Status", lambda s: int((s == "DJELOMIČNO").sum())),
            Not_Covered=("Coverage Status", lambda s: int((s == "NEPOKRIVENO").sum())),
            Manual_Review_Count=("Manual Review", lambda s: int(s.sum())),
            Avg_Best_Score=("Best Similarity Score", "mean"),
        ).reset_index()
        g["Striktna pokrivenost"] = g["Covered"] / g["Activity_Count"]
        g["Ponderirana pokrivenost"] = (g["Covered"] + 0.5 * g["Partial"]) / g["Activity_Count"]
        return g

    sum_prac = build_summary(["Practice ID", "Practice Name", "Objective ID", "Domain", "Area"])
    sum_obj = build_summary(["Objective ID", "Objective", "Domain", "Area"])
    sum_dom = build_summary(["Area", "Domain"])

    end_ts = datetime.now(timezone.utc).isoformat()
    run_info_df = pd.DataFrame([{
        "run_id": run_id,
        "company": args.company,
        "start_time": start_ts,
        "end_time": end_ts,
        "status": "SUCCESS",
        "results_count": len(res_df),
        "cobit_sha256": cobit_sha256,
        "model_version": model_ver,
        "covered_threshold": covered_th,
        "partial_threshold": partial_th,
        "chunk_size_words": c_size,
        "overlap_words": c_over,
        "normalization_version": cfg["project"]["normalization_version"],
    }])

    err_warn_df = pd.DataFrame(
        issues if issues else [{"source_file": "", "severity": "INFO", "code": "NONE", "message": "Nema upozorenja"}]
    )

    out_xlsx = output_dir / f"COBIT_2019_analiza_{args.company}.xlsx"
    with pd.ExcelWriter(out_xlsx, engine="openpyxl") as writer:
        res_df.to_excel(writer, sheet_name="Results_Activities", index=False)
        topk_df.to_excel(writer, sheet_name="TopK_Evidence", index=False)
        sum_prac.to_excel(writer, sheet_name="Summary_Practices", index=False)
        sum_obj.to_excel(writer, sheet_name="Summary_Objectives", index=False)
        sum_dom.to_excel(writer, sheet_name="Summary_Domains", index=False)
        run_info_df.to_excel(writer, sheet_name="Run_Info", index=False)
        err_warn_df.to_excel(writer, sheet_name="Errors_Warnings", index=False)

    manifest_payload = {
        "run_id": run_id,
        "status": "SUCCESS",
        "cobit_sha256": cobit_sha256,
        "model_version": cfg["project"]["model_id"],
        "segmentation": {"chunk_size_words": c_size, "overlap_words": c_over, "min_words": c_min},
        "normalization_version": cfg["project"]["normalization_version"],
        "files": file_summaries,
        "output_excel": str(out_xlsx),
    }
    save_cache_manifest(manifest_path, manifest_payload)
    print(f"[{run_id}] Analiza uspješno završena! Izvještaj: {out_xlsx}")

if __name__ == "__main__":
    main()
