from __future__ import annotations
import hashlib
import re
import unicodedata
from pathlib import Path
from typing import Iterator
import fitz
from docx import Document

def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode('utf-8')).hexdigest()

def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(65536), b''):
            h.update(chunk)
    return h.hexdigest()

def normalize_text(text: str) -> str:
    # Normaliziramo Unicode (NFKC) i sažimamo višestruke razmake, ali zadržavamo negacije, rokove, brojeve i uloge
    cleaned = unicodedata.normalize('NFKC', text).replace(' ', ' ')
    return re.sub(r'\s+', ' ', cleaned).strip()

def chunk_words(text: str, size: int = 140, overlap: int = 30, min_words: int = 25) -> Iterator[str]:
    # Segmentiramo tekst po riječima uz zadano preklapanje i minimalni broj riječi
    words = text.split()
    step = max(1, size - overlap)
    for start in range(0, len(words), step):
        part = words[start:start + size]
        if len(part) >= min_words:
            yield ' '.join(part)

def extract_pdf(path: Path, doc_hash: str) -> tuple[list[dict], list[dict]]:
    records, issues = [], []
    total_extracted_chars = 0
    with fitz.open(path) as pdf:
        for page_no, page in enumerate(pdf, start=1):
            text = page.get_text('text').strip()
            if text:
                total_extracted_chars += len(text)
                records.append({
                    'source_file': path.name,
                    'location': f'str. {page_no}',
                    'text': text,
                    'format': 'pdf',
                    'document_hash': doc_hash,
                })
    if total_extracted_chars == 0:
        issues.append({
            'source_file': path.name,
            'severity': 'WARNING',
            'code': 'OCR_REQUIRED',
            'message': 'PDF ne sadrži izdvojivi tekstualni sloj; potreban je OCR u zasebnoj fazi.',
        })
    return records, issues

def extract_docx(path: Path, doc_hash: str) -> tuple[list[dict], list[dict]]:
    records, issues = [], []
    doc = Document(str(path))
    para_idx = 0
    for p in doc.paragraphs:
        txt = p.text.strip()
        if txt:
            para_idx += 1
            records.append({
                'source_file': path.name,
                'location': f'odlomak {para_idx}',
                'text': txt,
                'format': 'docx',
                'document_hash': doc_hash,
            })
    for t_idx, table in enumerate(doc.tables, start=1):
        for r_idx, row in enumerate(table.rows, start=1):
            row_cells = [c.text.strip() for c in row.cells if c.text.strip()]
            if row_cells:
                records.append({
                    'source_file': path.name,
                    'location': f'tablica {t_idx}, redak {r_idx}',
                    'text': ' | '.join(row_cells),
                    'format': 'docx',
                    'document_hash': doc_hash,
                })
    if not records:
        issues.append({
            'source_file': path.name,
            'severity': 'WARNING',
            'code': 'EMPTY_DOCX',
            'message': 'DOCX dokument nema izdvojenog teksta u odlomcima ni tablicama.',
        })
    return records, issues

def extract_txt(path: Path, doc_hash: str) -> tuple[list[dict], list[dict]]:
    records, issues = [], []
    try:
        raw = path.read_text(encoding='utf-8-sig')
    except UnicodeDecodeError as exc:
        issues.append({
            'source_file': path.name,
            'severity': 'ERROR',
            'code': 'ENCODING_ERROR',
            'message': f'Greška UTF-8-SIG kodiranja: {exc}',
        })
        return records, issues

    lines = [ln.strip() for ln in raw.splitlines() if ln.strip()]
    if lines:
        records.append({
            'source_file': path.name,
            'location': f'retci 1-{len(lines)}',
            'text': ''.join(lines),
            'format': 'txt',
            'document_hash': doc_hash,
        })
    else:
        issues.append({
            'source_file': path.name,
            'severity': 'WARNING',
            'code': 'EMPTY_TXT',
            'message': 'TXT datoteka je prazna.',
        })
    return records, issues

def process_documents_folder(folder: Path, chunk_size: int = 140, overlap: int = 30, min_words: int = 25):
    chunks, file_summaries, issues = [], [], []
    if not folder.exists():
        issues.append({
            'source_file': str(folder),
            'severity': 'ERROR',
            'code': 'MISSING_FOLDER',
            'message': 'Mapa s ulaznim dokumentima ne postoji.',
        })
        return chunks, file_summaries, issues

    supported = sorted([p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in {'.pdf', '.docx', '.txt'}])
    for path in supported:
        doc_hash = sha256_file(path)
        ext = path.suffix.lower()
        if ext == '.pdf':
            raw_items, f_issues = extract_pdf(path, doc_hash)
        elif ext == '.docx':
            raw_items, f_issues = extract_docx(path, doc_hash)
        else:
            raw_items, f_issues = extract_txt(path, doc_hash)

        issues.extend(f_issues)
        doc_chunks = []
        total_chars = 0
        for item in raw_items:
            # Nikad ne mijenjamo izvorni dokazni tekst normaliziranim tekstom
            orig_unit = item['text']
            norm_unit = normalize_text(orig_unit)
            total_chars += len(norm_unit)
            for c_idx, seg in enumerate(chunk_words(norm_unit, size=chunk_size, overlap=overlap, min_words=min_words), start=1):
                chunk_id = f"{path.stem}::{item['location']}::c{c_idx}"
                doc_chunks.append({
                    'chunk_id': chunk_id,
                    'source_file': path.name,
                    'location': item['location'],
                    'original_text': orig_unit,
                    'normalized_text': seg,
                    'word_count': len(seg.split()),
                    'document_hash': doc_hash,
                })
        chunks.extend(doc_chunks)
        file_summaries.append({
            'source_file': path.name,
            'format': ext.lstrip('.'),
            'document_hash': doc_hash,
            'extracted_chars': total_chars,
            'segments_count': len(doc_chunks),
            'warnings_count': len(f_issues),
        })
    return chunks, file_summaries, issues
