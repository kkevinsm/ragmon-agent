# RAGMON — Event-Driven RAG Agent for PDF/DOCX Q&A (Portfolio Project)

Aplikasi tanya-jawab dokumen (PDF, DOCX, MD, TXT) berbasis **Retrieval-Augmented Generation (RAG)** dengan orkestrasi *event-driven* menggunakan **Inngest**, **FastAPI**, **Qdrant**, **LlamaIndex**, dan antarmuka **Streamlit** dwi-bahasa (ID/EN).

## Tech Stack
- **Orkestrasi & Observability:** Inngest (`inngest` + `inngest-cli`)
- **Backend API:** FastAPI + Uvicorn
- **Vector Database:** Qdrant (Docker atau mode embedded lokal)
- **Document Parsing & Chunking:** LlamaIndex (`PDFReader`, `DocxReader`, `SentenceSplitter`) + Tesseract OCR (`pypdfium2`, `pytesseract`)
- **Embedding Lokal:** SentenceTransformers (`BAAI/bge-small-en-v1.5`, 384-d)
- **LLM:** Gemini CLI OAuth lokal (default) atau `GEMINI_API_KEY` via Gemini REST API
- **Frontend UI:** Streamlit

---

## Arsitektur

### Alur Ingest Dokumen (`rag/ingest_pdf`)
```mermaid
flowchart LR
    U["Upload Dokumen (PDF/DOCX/MD/TXT)"] --> E["Inngest Event: rag/ingest_pdf"]
    E --> L["Step: load-and-chunk (PDFReader / Tesseract OCR)"]
    L --> PC["Parent-Child Chunking (1500 / 350)"]
    PC --> EM["Step: embed-and-upsert (BAAI/bge-small-en-v1.5)"]
    EM --> Q["Qdrant Vector DB"]
```

### Alur Query & Generasi Jawaban (`rag/query_pdf_ai`)
```mermaid
flowchart LR
    C["Pertanyaan + Chat History"] --> E["Inngest Event: rag/query_pdf_ai"]
    E --> RW["Step: rewrite-query (jika ada chat_history)"]
    RW --> S["Step: embed-and-search (Qdrant Hybrid Search)"]
    S --> G["Step: generate-answer (Gemini CLI OAuth / REST)"]
    G --> R["Jawaban + Sitasi Sumber & Halaman"]
```

---

## Retrieval & Preprocessing
- **Hybrid Search (`QdrantStorage.search`):** Menggabungkan *dense cosine similarity* dari Qdrant (`0.70`) dengan skor BM25 lexical (`0.30`) saat `mode="hybrid"` (default) dan ada kecocokan kata kunci, serta menerapkan `score_threshold` (default `0.25`) untuk menyaring konteks yang kurang relevan. Mode `mode="vector"` juga tersedia untuk pencarian vektor murni.
- **Parent-Child Chunking:** Teks dipecah menjadi potongan *parent* (`chunk_size=1500`, `chunk_overlap=150`) dan *child* (`chunk_size=350`, `chunk_overlap=50`). Pencarian dilakukan di level *child* agar presisi, sedangkan konteks yang dikirim ke LLM dan ditampilkan di bukti kutipan adalah *parent_text* yang lebih utuh.
- **OCR Fallback:** Jika PDF tidak memiliki layer teks (hasil scan) dan opsi OCR aktif, `data_loader.py` merender halaman PDF via `pypdfium2` dan mengekstrak teks menggunakan `pytesseract`.

---

## Orkestrasi Inngest (`main.py`)
Seluruh alur ingest dan query berjalan sebagai fungsi Inngest dengan pembatasan beban dan *step* yang dapat di-*retry* otomatis:
- **`rag/ingest_pdf`:**
  - `Throttle`: maksimal `2` eksekusi per `1 menit`
  - `RateLimit`: maksimal `1` eksekusi per `4 jam` per `event.data.source_id`
  - `Concurrency`: maksimal `2` job paralel
  - *Steps*: `load-and-chunk`, `embed-and-upsert`
- **`rag/query_pdf_ai`:**
  - `Throttle`: maksimal `10` eksekusi per `1 menit`
  - `Concurrency`: maksimal `3` job paralel
  - *Steps*: `rewrite-query` (dijalankan saat `chat_history` tersedia), `embed-and-search`, `generate-answer`

---

## Evaluasi Retrieval (`Vector-Only` vs `Hybrid`)
Evaluasi dijalankan langsung terhadap `QdrantStorage.search` (koleksi lokal `eval_documents`, tanpa Inngest dan tanpa LLM) pada **24 pertanyaan** (`8 factual`, `8 keyword`, `8 paraphrase`) dari 3 dokumen di `eval/docs/` (termasuk 1 PDF scan via OCR), dengan `BAAI/bge-small-en-v1.5` (384-d), `top_k=5`, dan `score_threshold=0.25` (hasil lengkap di [eval/results.md](eval/results.md)):

### Perbandingan Keseluruhan
| Mode | Pertanyaan | Hit@1 | Hit@3 | Hit@5 | MRR@5 |
|---|---:|---:|---:|---:|---:|
| Vector-Only | 24 | 33.3% | 58.3% | 58.3% | 0.424 |
| Hybrid (Vector + BM25) | 24 | 70.8% | 79.2% | 79.2% | 0.743 |

### Breakdown per Tipe Pertanyaan
| Tipe | Mode | Pertanyaan | Hit@1 | Hit@3 | Hit@5 | MRR@5 |
|---|---|---:|---:|---:|---:|---:|
| `factual` | Vector-Only | 8 | 50.0% | 62.5% | 62.5% | 0.542 |
| `factual` | Hybrid | 8 | 87.5% | 87.5% | 87.5% | 0.875 |
| `keyword` | Vector-Only | 8 | 37.5% | 75.0% | 75.0% | 0.500 |
| `keyword` | Hybrid | 8 | 87.5% | 100.0% | 100.0% | 0.917 |
| `paraphrase` | Vector-Only | 8 | 12.5% | 37.5% | 37.5% | 0.229 |
| `paraphrase` | Hybrid | 8 | 37.5% | 50.0% | 50.0% | 0.438 |

Untuk menjalankan ulang evaluasi:
```bash
uv run python eval/run_eval.py
```

---

## Keterbatasan
- **Skalabilitas BM25:** Skor BM25 dihitung di memori Python atas point yang di-scroll dari Qdrant (`max_points=2000`), sehingga tidak dirancang untuk koleksi dokumen berskala besar.
- **Belum ada deploy publik & CI:** Aplikasi saat ini hanya dijalankan secara lokal dan belum memiliki pipeline Continuous Integration (CI).
- **Ukuran dataset evaluasi kecil:** Evaluasi baru mencakup 24 pertanyaan dari 3 dokumen (1 manual book asli dan 2 dokumen sintetis untuk menguji kode teknis dan OCR).
- **Ketergantungan LLM eksternal:** Generasi jawaban dan *query rewriting* membutuhkan **Gemini CLI OAuth** lokal atau `GEMINI_API_KEY` di `.env` (belum mendukung model *open-weights* lokal seperti Ollama).

---

## Cara Menjalankan

### Cara Cepat (1 Perintah)
```bash
./start.sh
```
Tekan `Ctrl+C` untuk menghentikan seluruh service sekaligus.

### Cara Manual (3 Terminal Terpisah)
1. **Pastikan Qdrant (Docker) Menyala** (atau atur `QDRANT_URL=local` di `.env`):
   ```bash
   docker compose up -d
   ```
2. **Terminal 1 — Jalankan FastAPI Backend:**
   ```bash
   uv run uvicorn main:app --reload --port 8000
   ```
3. **Terminal 2 — Jalankan Inngest Dev Server:**
   ```bash
   npx inngest-cli@latest dev -u http://127.0.0.1:8000/api/inngest --no-discovery
   ```
   Dashboard Inngest tersedia di `http://localhost:8288`.
4. **Terminal 3 — Jalankan Streamlit UI:**
   ```bash
   uv run streamlit run streamlit_app.py
   ```

## Pengujian
```bash
uv run pytest -v
```
