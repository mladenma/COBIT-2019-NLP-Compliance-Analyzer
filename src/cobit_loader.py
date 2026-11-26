from __future__ import annotations
import hashlib
from pathlib import Path
import openpyxl
import pandas as pd

REQUIRED_ACTIVITY_COLS = [
    'Area', 'Domain', 'Objective ID', 'Objective',
    'Practice ID', 'Practice Name', 'Activity'
]
REQUIRED_SHEETS = ['Objectives', 'Objectives-Practices', 'Activities']

def compute_file_sha256(path: Path) -> str:
    # Računamo SHA-256 hash datoteke u blokovima radi sljedivosti i cache invalidacije
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(65536), b''):
            h.update(block)
    return h.hexdigest()

def audit_workbook_structure(path: Path) -> dict:
    # Provjeravamo listove, broj ciljeva/praksi te eventualne #REF! ili oštećene nazive
    wb = openpyxl.load_workbook(path, data_only=True)
    missing_sheets = [s for s in REQUIRED_SHEETS if s not in wb.sheetnames]
    if missing_sheets:
        raise ValueError(f'Nedostaju obavezni listovi u radnoj knjizi: {missing_sheets}')

    broken_refs = []
    for sheet_name in REQUIRED_SHEETS:
        ws = wb[sheet_name]
        for r_idx, row in enumerate(ws.iter_rows(values_only=True), start=1):
            for c_idx, val in enumerate(row, start=1):
                if isinstance(val, str) and '#REF!' in val:
                    broken_refs.append((sheet_name, r_idx, c_idx))

    df_obj = pd.read_excel(path, sheet_name='Objectives', engine='openpyxl')
    df_prac = pd.read_excel(path, sheet_name='Objectives-Practices', engine='openpyxl')
    return {
        'sheets': wb.sheetnames,
        'objectives_rows': len(df_obj),
        'practices_rows': len(df_prac),
        'broken_ref_count': len(broken_refs),
        'defined_names_count': len(wb.defined_names),
    }

def load_activities(path: Path) -> pd.DataFrame:
    # Učitavamo list Activities i provjeravamo da ima točno 1.202 ne-prazne aktivnosti
    df = pd.read_excel(path, sheet_name='Activities', engine='openpyxl')
    missing = [c for c in REQUIRED_ACTIVITY_COLS if c not in df.columns]
    if missing:
        raise ValueError(f'Nedostaju stupci: {missing}')

    df = df[REQUIRED_ACTIVITY_COLS].copy()
    empty_mask = df['Activity'].isna() | (df['Activity'].astype(str).str.strip() == '')
    empty_count = int(empty_mask.sum())
    if empty_count > 0:
        print(f'Upozorenje: pronađeno {empty_count} praznih redaka u stupcu Activity — uklanjamo ih.')

    df = df[~empty_mask].copy()
    df['Activity'] = df['Activity'].astype(str).str.strip()
    dup_count = int(df.duplicated(subset=['Practice ID', 'Activity']).sum())
    if dup_count > 0:
        print(f'Info: pronađeno {dup_count} duplikata po paru (Practice ID, Activity).')

    df = df.reset_index(drop=True)
    if len(df) != 1202:
        raise ValueError(f'Očekivano 1202 aktivnosti, pronađeno {len(df)}')

    df.insert(0, 'Activity Row ID', range(1, len(df) + 1))
    return df
