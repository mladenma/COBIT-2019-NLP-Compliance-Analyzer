# COBIT 2019 NLP Compliance Analyzer (`Projekt_NLP_4`)

**Automatska semantička provjera usklađenosti internih IT akata (PDF, DOCX, TXT) s okvirom COBIT 2019 uz dokaznu sljedivost i potpuno offline izvođenje na lokalnom Windows računalu.**

---

## 1\. Opis problema i cilj projekta

U reguliranim organizacijama uspostavljenost internih politika, procedura i odluka u skladu s važećim standardima i regulatornim okvirima (poput COBIT 2019, DORA-e, NIST-a ili GDPR-a) temeljni je preduvjet za učinkovito upravljanje IT rizicima. Ručna revizija usklađenosti tisuća stranica internih akata u odnosu na **1.202 referentne aktivnosti** okvira COBIT 2019 vremenski je zahtjevna i podložna previdima.

Cilj ovog projekta je razvoj lokalnog AI/NLP alata koji:

1. Učitava referentni skup **COBIT 2019** (`40` ciljeva, `231` praksa, `1.202` aktivnosti).  
2. Izdvaja i strukturira tekst iz internih akata organizacije u formatima **PDF, DOCX i TXT** (uključujući višejezično uparivanje engleskih COBIT aktivnosti i hrvatskih internih dokumenata).  
3. Pronalazi semantički najsličnije dokazne odlomke (Top-5 kandidata po aktivnosti) koristeći višejezične neuronske vektorske reprezentacije (*embeddings*) i leksički TF-IDF *baseline*.  
4. Klasificira razinu pokrivenosti svake aktivnosti (`POKRIVENO`, `DJELOMIČNO`, `NEPOKRIVENO`) uz označavanje graničnih slučajeva za stručnu provjeru.  
5. Izvozi strukturirani revizorski izvještaj **`COBIT_2019_analiza_<skup>.xlsx`** s potpunom sljedivošću (izvorna datoteka, točna lokacija u dokumentu, izvorni tekst dokaza, metrike sličnosti i agregirani sažeci po praksama, ciljevima i domenama).  
6. Omogućuje **100 % offline rad** na lokalnom računalu bez priključka na internet (čak i na “slabim” strojevima s 4 GB RAM-a), čime se štiti povjerljivost osjetljive korporativne dokumentacije.

> **Važna metodološka napomena:** Visok rezultat semantičke sličnosti (*similarity score*) ne predstavlja automatsko revizorsko mišljenje. Rezultat sustava služi kao **podrška revizoru**, jer potpuna usklađenost zahtijeva da dokazni odlomak stvarno propisuje radnju, odgovornost ili kontrolu, a ne samo da općenito spominje srodnu temu.

---

## 2\. Izvori i struktura podataka

### Referentni skup: `COBIT_2019.xlsx`

* **Struktura:** Radna knjiga s tri obvezna lista (`Objectives`, `Objectives-Practices`, `Activities`).  
* **Opseg:** `40` upravljačkih i menadžment ciljeva (*Objectives*), `231` praksa (*Practices*) i `1.202` pojedinačne aktivnosti (*Activities*) raspoređene kroz 5 domena (`EDM`, `APO`, `BAI`, `DSS`, `MEA`).  
* **Ključni stupci:** `Area`, `Domain`, `Objective ID`, `Objective`, `Practice ID`, `Practice Name`, `Activity`.  
* **Validacija integriteta:** Automatska provjera prisutnosti listova, izostanka `#REF!` pogrešaka, potvrda točnog broja od 1.202 aktivnosti i izračun SHA-256 kontrolnog zbroja datoteke.

### Testni skupovi dokumenata (`input_docs/`)

Sustav je razvijen i validiran nad tri sintetska skupa internih akata na hrvatskom jeziku:

* **`company_1` (visoka pokrivenost):** `Korporativno_IT_upravljanje_SVE.docx` i `Operativno_IT_upravljanje_SVE.docx` — sveobuhvatni interni akti koji sustavno pokrivaju COBIT aktivnosti kroz sve domene.  
* **`company_2` (djelomična pokrivenost):** `Korporativno_IT_upravljanje_5.pdf`, `Korporativno_IT_upravljanje_0d_1_do_3.docx`, `Operativno_IT_upravljanje_30_do_35.txt`, `Operativno_IT_upravljanje_0d_1_do_20.docx` — nepotpuni interni akti s manje propisanih aktivnosti (služi za provjeru osjetljivosti sustava i kontrolu lažno pozitivnih pogodaka).  
* **`demo` (brzi testni skup):** Podskup od 3 dokumenta (`.pdf`, `.docx`, `.txt`) za brzu verifikaciju ekstrakcije i demonstraciju rada u offline načinu.

*(Napomena: Zbog autorskih prava ISACA-e, datoteka `COBIT_2019.xlsx` nije uključena u javni repozitorij; za lokalno pokretanje potrebno ju je smjestiti u korijensku mapu projekta.)*

---

## 3\. Arhitektura rješenja i NLP metode

Sustav je implementiran modularno u Pythonu (`src/`), razvijen i evaluiran u **Google Colabu**, a zatim zapakiran za **offline Windows x64 (Python 3.11 CPU)** okruženje.

### Faze obrade (*Pipeline*):

1. **Ekstrakcija teksta (`src/ingest_chunk.py`):**  
   * **PDF (`PyMuPDF` / `fitz`):** Izdvajanje teksta po stranicama (`location: str. X`). Ako PDF ne sadrži tekstualni sloj, sustav evidentira upozorenje `OCR_REQUIRED` u izvještaju.  
   * **DOCX (`python-docx`):** Izdvajanje teksta iz svih odlomaka (`odlomak X`) i ćelija tablica (`tablica X, redak Y`).  
   * **TXT (`pathlib`):** Čitanje u `UTF-8-SIG` kodiranju uz evidenciju pogrešaka kodiranja (`ENCODING_ERROR`).  
2. **Normalizacija i segmentacija (`src/ingest_chunk.py`):**  
   * Unicode **NFKC** normalizacija i sažimanje bjelina (`v1_nfkc_ws`) uz strogo očuvanje negacija, modalnih glagola, rokova, uloga i brojčanih vrijednosti. Izvorni dokazni tekst (`original_text`) čuva se netaknut za revizorski prikaz.  
   * Segmentacija po riječima s preklapanjem (*sliding window*): `chunk_size = 140` riječi, `overlap = 30` riječi, `min_words = 25` riječi.  
3. **Vektorske reprezentacije i pretraživanje (`src/retrieval_pipeline.py`):**  
   * **Leksički *baseline*:** `TF-IDF` (`ngram_range=(1, 2)`) kao objašnjiva referenca (koja zbog jezične razlike EN–HR očekivano daje niže vrijednosti).  
   * **Semantički model:** Višejezični Transformer **`sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`** (384-dimenzionalni L2-normalizirani *embeddings*, `float32`) koji omogućuje izravno međujezično uparivanje engleskih COBIT opisa i hrvatskih dokumenata.  
   * **Blokovski Top-K *retrieval*:** Izračun kosinusne sličnosti (skalarni produkt normaliziranih vektora) u memorijski ograničenim blokovima (`query_block_size`, `document_block_size`) s izdvajanjem **Top-5** najsličnijih segmenata po aktivnosti, što omogućuje izvođenje na računalima s **4 GB RAM-a**.  
4. **Klasifikacija i zastavice za reviziju (`src/retrieval_pipeline.py`):**  
   * `POKRIVENO`: `score >= covered_threshold` (kalibrirano na **`0.70`**)  
   * `DJELOMIČNO`: `partial_threshold <= score < covered_threshold` (kalibrirano na **`0.58`**)  
   * `NEPOKRIVENO`: `score < partial_threshold`  
   * `Manual Review = True`: Automatski se aktivira ako je rezultat unutar margine `±0.03` oko pragova ili ako dokazni tekst sadrži signal negacije (`ne`, `nije`, `bez`, `zabrana`, `neovlašteno` i sl.).  
5. **Cache i sljedivost (*Audit Trail*):**  
   * Izračunati vektori (`activity_embeddings.npy`, `document_embeddings.npy`) i segmenti (`document_chunks.parquet`) spremaju se u lokalni cache s manifestom (`cache_manifest.json`) koji provjerava SHA-256 hash ulaznih dokumenata, verziju modela i parametre segmentacije.

---

## 4\. Kalibracija pragova i ostvareni rezultati

### Evaluacija na uzorku \~200 COBIT aktivnosti&nbsp;

Na stratificiranom uzorku od \~200 COBIT aktivnosti (`results/gold_standard_sample.csv`) provedena je evaluacija pragova u rasponu `0.50 – 0.85` (korak `0.01`)\[cite: 110\]:

| Prag (`threshold`) | Precision | Recall | F1-score | FPR (lažno pozitivni) | Napomena |
| :---: | :---: | :---: | :---: | :---: | :---- |
| 0.68 | 0.5098 | 0.6842 | 0.5843 | 0.1553 | Viši recall, ali previše lažno pozitivnih |
| 0.69 | 0.5854 | 0.6316 | 0.6076 | 0.1056 | Najviši F1 |
| **0.70** | **0.6286** | **0.5789** | **0.6027** | **0.0807** | **Odabrani prag (`covered_threshold`) — bolji balans precisiona i niskog FPR-a**&nbsp; |
| 0.71 | 0.6452 | 0.5263 | 0.5797 | 0.0683 | Značajniji pad recalla |
| 0.72 | 0.6538 | 0.4474 | 0.5312 | 0.0559 | Početna hipoteza (prestrogo za parafraze) |

Usporedba pokrivenosti: `Company 1` vs. `Company 2` (pragovi `0.70` / `0.58`)

| Skup dokumenata | `POKRIVENO` | `DJELOMIČNO` | `NEPOKRIVENO` | Striktna pokrivenost | Ponderirana pokrivenost |
| :---- | :---: | :---: | :---: | :---: | :---: |
| **`Company 1`**&nbsp; | **704** (58,57 %) | **457** (38,02 %) | **41** (3,41 %) | **58,57 %** | **77,58 %** |
| **`Company 2`**&nbsp; | **606** (50,42 %) | **509** (42,35 %) | **87** (7,24 %) | **50,42 %** | **71,59 %** |
| **`Demo`** (3 ogledna akta) | **185** (15,39 %) | **579** (48,17 %) | **438** (36,44 %) | **15,39 %** | **39,48 %** |

Usporedba po COBIT 2019 domenama (Company 1 vs. Company 2):

| Domena | Broj aktivnosti | Striktna `Company 1` | Striktna `Company 2` | Ponderirana `Company 1` | Ponderirana `Company 2` |
| :---- | :---: | :---: | :---: | :---: | :---: |
| **EDM** (*Governance*) | 86 | 59,30 % | 55,81 % | 77,33 % | 75,00 % |
| **APO** (*Management*) | 438 | 63,01 % | 62,79 % | 80,59 % | 80,14 % |
| **BAI** (*Management*) | 363 | **63,36 %** | **47,11 %** | **80,17 %** | **68,32 %** |
| **DSS** (*Management*) | 206 | **41,26 %** | **23,79 %** | **66,50 %** | **54,13 %** |
| **MEA** (*Management*) | 109 | 56,88 % | 57,80 % | 77,98 % | 78,44 % |

Najizraženije razlike između `Company 1` i `Company 2` vidljive su u operativno-implementacijskim domenama **BAI** (*Build, Acquire and Implement* i **DSS** (*Deliver, Service and Support*, što približno odgovara strukturi nedostajućih procedura u `Company 2`.

---

## 5\. Struktura repozitorija

````
├── README.md                                  # Dokumentacija projekta i pregled rezultata
├── LICENSE                                    # Licenca projekta
├── .gitignore                                 # Isključivanje velikih binarnih datoteka (.venv, modeli, cache)
├── requirements.txt                           # Popis Python ovisnosti
├── config/
│   └── config.yaml                            # Konfiguracija modela, segmentacije, pragova i CPU/RAM limita
├── src/
│   ├── __init__.py
│   ├── cobit_loader.py                        # Validacija i učitavanje COBIT_2019.xlsx + SHA-256 hashing
│   ├── ingest_chunk.py                        # Ekstrakcija (PDF, DOCX, TXT), NFKC normalizacija i segmentacija
│   ├── retrieval_pipeline.py                  # TF-IDF baseline, blokovski Top-K retrieval i klasifikacija
│   └── run_local.py                           # Glavna CLI skripta za lokalno offline izvođenje i Excel izvoz
├── tests/
│   ├── test_unit_pipeline.py                  # Jedinični testovi (normalizacija, overlap, Top-K, pragovi, TF-IDF)
│   └── test_integration_e2e.py                # Integracijski end-to-end test (PDF/DOCX/TXT + lokalni model + Excel)
├── notebooks/
│   └── Projekt_NLP_4_Colab.ipynb              # Razvojna Jupyter bilježnica iz Google Colaba
├── docs/
│   └── Upute_za_offline_implementaciju.pdf    # Tehnički priručnik za izradu Windows wheelhouse paketa i offline rad
├── results/
│   ├── COBIT_2019_analiza_demo.xlsx           # Izvještaj za demo skup (7 radnih listova)
│   ├── COBIT_2019_analiza_company_1.xlsx      # Izvještaj za Company 1 (7 radnih listova)
│   ├── COBIT_2019_analiza_company_2.xlsx      # Izvještaj za Company 2 (7 radnih listova)
│   ├── usporedba_kompanija_domene.xlsx        # Komparativna tablica po domenama
│   ├── gold_standard_sample.csv               # Uzorak za kalibraciju pragova
│   ├── usporedba_domena_pokrivenost.png       # Grafikon striktne i ponderirane pokrivenosti po domenama
│   ├── usporedba_statusa_kompanije.png        # Grafikon raspodjele statusa (1.202 aktivnosti)
│   └── screenshots/
│       └── offline_demo_pokretanje.png        # Dokaz izvođenja na lokalnom Windows računalu bez mreže
└── presentation/
    └── Projekt_NLP_4_Prezentacija.pdf         # Prezentacija projekta
```[cite: 88, 125]

---

## 6. Preuzimanje modela i upute za pokretanje

### Embedding model
Zbog veličine datoteka modela (`~471 MB`), težine modela nisu pohranjene izravno u Git repozitoriju. Model je javno dostupan na Hugging Face Hubu:
* **Model ID:** [`sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`](https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2)[cite: 88]

Za offline rad model se jednokratno preuzima i sprema u lokalnu mapu `models/paraphrase-multilingual-MiniLM-L12-v2/`, nakon čega se učitava isključivo s diska (`local_files_only=True`) uz varijable okruženja `HF_HUB_OFFLINE=1` i `TRANSFORMERS_OFFLINE=1`[cite: 101, 125].

### Lokalna instalacija i pokretanje (Python 3.11+)

1. **Kloniranje repozitorija i instalacija ovisnosti:**
   ```bash
   git clone [https://github.com/](https://github.com/)<vase-korisnicko-ime>/COBIT-2019-NLP-Compliance-Analyzer.git
   cd COBIT-2019-NLP-Compliance-Analyzer
   python -m venv .venv
   # Windows:
   .venv\Scripts\activate
   pip install -r requirements.txt
   ```[cite: 88, 125]

2. **Preuzimanje modela za lokalni offline rad (dok postoji pristup internetu):**
   ```bash
   python -c "from sentence_transformers import SentenceTransformer; m = SentenceTransformer('sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2', device='cpu'); m.save('models/paraphrase-multilingual-MiniLM-L12-v2')"
   ```[cite: 101]

3. **Pokretanje jediničnih i integracijskih testova:**
   ```bash
   python -m compileall src tests
   pytest -v tests
   ```[cite: 125]

4. **Pokretanje analize nad odabranim skupom dokumenata:**
   ```bash
   python src/run_local.py --company demo
   ```[cite: 88, 125]
   *(Detaljne upute za izradu potpunog offline Windows Python 3.11 `wheelhouse` instalacijskog paketa bez pristupa internetu nalaze se u `docs/Upute_za_offline_implementaciju.pdf`[cite: 88, 125].)*

---

## 7. Ograničenja i smjernice za daljnji razvoj

* **Potreba za revizorskom verifikacijom:** Semantička sličnost prepoznaje tematsku i značenjsku bliskost, ali ne zamjenjuje stručnu prosudbu revizora (osobito kod uvjetnih formulacija, iznimki i organizacijskih uloga).
* **Skenirani PDF dokumenti:** PDF datoteke bez tekstualnog sloja sustav automatski detektira i označava statusom `OCR_REQUIRED` u listu `Errors_Warnings`, dok se sam OCR provodi kao zasebna predobradna faza.
* **Višečlani dokazi:** Ako je pojedina COBIT aktivnost pokrivena tek kombinacijom pravila iz više odvojenih odlomaka ili dokumenata, pojedinačni segment može dobiti ocjenu `DJELOMIČNO` umjesto `POKRIVENO`.
* **Proširivost:** Modularna struktura i YAML konfiguracija omogućuju jednostavnu primjenu istog *pipelinea* na druge regulatorne okvire (npr. DORA, ISO/IEC 27001, NIST CSF, GDPR) zamjenom referentne tablice zahtjeva.
````

&nbsp;