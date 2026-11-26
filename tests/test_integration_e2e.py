from __future__ import annotations
import sys
from pathlib import Path
import fitz
import numpy as np
import pandas as pd
from docx import Document
from sentence_transformers import SentenceTransformer

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DRIVE_ROOT = PROJECT_ROOT.parent
SRC_PATH = PROJECT_ROOT / "src"
if str(SRC_PATH) not in sys.path:
    sys.path.insert(0, str(SRC_PATH))

from cobit_loader import audit_workbook_structure, load_activities
from ingest_chunk import process_documents_folder
from retrieval_pipeline import block_top_k, classify_score


def test_cobit_workbook_integrity():
    cobit_file = DRIVE_ROOT / "COBIT_2019.xlsx"
    if not cobit_file.exists():
        return
    info = audit_workbook_structure(cobit_file)
    assert info["objectives_rows"] == 40
    assert info["practices_rows"] == 231
    assert info["broken_ref_count"] == 0
    df = load_activities(cobit_file)
    assert len(df) == 1202


def test_end_to_end_pdf_docx_txt_and_excel(tmp_path: Path):
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()

    # 1. TXT dokument
    txt_file = docs_dir / "politika.txt"
    txt_file.write_text(
        "Uprava organizacije obvezno uspostavlja i redovito održava sustav upravljanja informacijskom sigurnošću "
        "te imenuje odgovornu osobu za nadzor usklađenosti sa zakonskim i regulatornim zahtjevima svake godine.",
        encoding="utf-8-sig",
    )

    # 2. DOCX dokument s odlomkom i tablicom
    docx_file = docs_dir / "procedura.docx"
    doc = Document()
    doc.add_paragraph(
        "Svaki sigurnosni incident mora se prijaviti timu za odgovor na incidente odmah po uočavanju te evidentirati u registru."
    )
    tbl = doc.add_table(rows=1, cols=2)
    tbl.cell(0, 0).text = "Kontrola promjena"
    tbl.cell(0, 1).text = "Sve promjene u produkcijskom sustavu odobrava odbor za promjene prije uvođenja u rad."
    doc.save(str(docx_file))

    # 3. Tekstualni PDF + prazan PDF (OCR_REQUIRED)
    pdf_file = docs_dir / "pravilnik.pdf"
    pdf = fitz.open()
    page = pdf.new_page()
    page.insert_text((72, 72), "Sigurnosne kopije podataka izrađuju se dnevno i testiraju kvartalno prema planu oporavka.")
    pdf.save(str(pdf_file))
    pdf.close()

    empty_pdf = docs_dir / "skenirani.pdf"
    epdf = fitz.open()
    epdf.new_page()
    epdf.save(str(empty_pdf))
    epdf.close()

    chunks, summaries, issues = process_documents_folder(docs_dir, chunk_size=140, overlap=30, min_words=10)
    assert len(chunks) >= 3
    assert len(summaries) == 4
    assert any(i["code"] == "OCR_REQUIRED" and i["source_file"] == "skenirani.pdf" for i in issues)

    model_dir = PROJECT_ROOT / "models" / "paraphrase-multilingual-MiniLM-L12-v2"
    model = SentenceTransformer(str(model_dir), device="cpu", local_files_only=True)

    activities = [
        "Uspostaviti i održavati okvir upravljanja informacijskom sigurnošću",
        "Evidentirati i rješavati sigurnosne incidente prema proceduri",
        "Odobravati promjene u produkcijskom okruženju prije primjene",
    ]
    act_vecs = model.encode(activities, normalize_embeddings=True).astype(np.float32)
    chk_vecs = model.encode([c["normalized_text"] for c in chunks], normalize_embeddings=True).astype(np.float32)

    assert not np.isnan(act_vecs).any() and not np.isinf(act_vecs).any()
    assert not np.isnan(chk_vecs).any() and not np.isinf(chk_vecs).any()

    top_scores, top_idx = block_top_k(act_vecs, chk_vecs, top_k=3, query_block_size=2, document_block_size=2)
    rows = []
    for i, act in enumerate(activities):
        sc = float(top_scores[i, 0])
        c = chunks[int(top_idx[i, 0])]
        st, mr = classify_score(sc, c["original_text"], covered_th=0.70, partial_th=0.58)
        assert c["source_file"] and c["location"] and c["original_text"]
        rows.append({
            "Activity": act,
            "Best Similarity Score": sc,
            "Coverage Status": st,
            "Matched Source File": c["source_file"],
            "Matched Location": c["location"],
            "Matched Text": c["original_text"],
            "Manual Review": mr,
        })

    out_excel = tmp_path / "test_output.xlsx"
    pd.DataFrame(rows).to_excel(out_excel, index=False)
    assert out_excel.exists()
