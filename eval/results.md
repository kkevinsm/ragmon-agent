# RAGMON Retrieval Evaluation Results

- **Tanggal:** 2026-12-18
- **Jumlah Pertanyaan:** 24
- **Model Embedding:** `BAAI/bge-small-en-v1.5` (384-d)
- **top_k:** `5`
- **score_threshold:** `0.25`
- **Koleksi Qdrant:** `eval_documents` (mode lokal/embedded)

## Ringkasan Dokumen Evaluasi

| Dokumen | Chunks | OCR Digunakan |
|---|---:|---|
| `Incident_Runbook_Service_API.pdf` | 4 | Tidak |
| `Manual_Book_Timeline_Builder_Online.pdf` | 28 | Tidak |
| `Scanned_Office_Policy_Notice.pdf` | 3 | Ya |

## Perbandingan Keseluruhan (Vector-Only vs Hybrid)

| Mode | Pertanyaan | Hit@1 | Hit@3 | Hit@5 | MRR@5 |
|---|---:|---:|---:|---:|---:|
| Vector-Only | 24 | 33.3% | 58.3% | 58.3% | 0.424 |
| Hybrid (Vector + BM25) | 24 | 70.8% | 79.2% | 79.2% | 0.743 |

## Breakdown per Tipe Pertanyaan

| Tipe | Mode | Pertanyaan | Hit@1 | Hit@3 | Hit@5 | MRR@5 |
|---|---|---:|---:|---:|---:|---:|
| `factual` | Vector-Only | 8 | 50.0% | 62.5% | 62.5% | 0.542 |
| `factual` | Hybrid | 8 | 87.5% | 87.5% | 87.5% | 0.875 |
| `keyword` | Vector-Only | 8 | 37.5% | 75.0% | 75.0% | 0.500 |
| `keyword` | Hybrid | 8 | 87.5% | 100.0% | 100.0% | 0.917 |
| `paraphrase` | Vector-Only | 8 | 12.5% | 37.5% | 37.5% | 0.229 |
| `paraphrase` | Hybrid | 8 | 37.5% | 50.0% | 50.0% | 0.438 |
