"""Evaluasi retrieval vector-only vs hybrid pada QdrantStorage tanpa Inngest/LLM."""

from collections import defaultdict
from datetime import date
import json
from pathlib import Path
import sys
import uuid

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from data_loader import EMBED_MODEL_NAME, embed_text, load_and_chunk_with_status
from vector_db import EMBEDDING_DIM, QdrantStorage
from qdrant_client.models import Distance, VectorParams

EVAL_DIR = Path(__file__).resolve().parent
DOCS_DIR = EVAL_DIR / "docs"
DATASET_PATH = EVAL_DIR / "dataset.jsonl"
RESULTS_PATH = EVAL_DIR / "results.md"
EVAL_COLLECTION = "eval_documents"
TOP_K = 5
SCORE_THRESHOLD = 0.25


def is_hit(evidence: dict, source_id: str, gold_pages: list[str]) -> bool:
    """Mengembalikan True jika evidence berasal dari source_id dan page_label yang tepat."""
    ev_source = str(evidence.get("source", ""))
    ev_page = str(evidence.get("page_label", "")).strip()
    return ev_source == source_id and ev_page in {str(p).strip() for p in gold_pages}


def compute_retrieval_metrics(records: list[dict]) -> dict[str, float]:
    """Menghitung hit@1, hit@3, hit@5, dan MRR@5 dari daftar hasil per pertanyaan.

    Setiap item dalam `records` berisi:
    - `evidences`: list[dict] berurutan sesuai peringkat hasil pencarian
    - `source_id`: str nama dokumen target
    - `gold_pages`: list[str] daftar halaman jawaban benar
    """
    total = len(records)
    if total == 0:
        return {"count": 0, "hit@1": 0.0, "hit@3": 0.0, "hit@5": 0.0, "mrr@5": 0.0}

    hit1 = 0
    hit3 = 0
    hit5 = 0
    rr_sum = 0.0

    for rec in records:
        evidences = rec.get("evidences", [])[:5]
        source_id = str(rec.get("source_id", ""))
        gold_pages = [str(p) for p in rec.get("gold_pages", [])]

        first_rank = None
        for idx, ev in enumerate(evidences, start=1):
            if is_hit(ev, source_id, gold_pages):
                first_rank = idx
                break

        if first_rank is not None:
            if first_rank <= 1:
                hit1 += 1
            if first_rank <= 3:
                hit3 += 1
            if first_rank <= 5:
                hit5 += 1
            rr_sum += 1.0 / first_rank

    return {
        "count": total,
        "hit@1": hit1 / total,
        "hit@3": hit3 / total,
        "hit@5": hit5 / total,
        "mrr@5": rr_sum / total,
    }


def _load_dataset(path: Path) -> list[dict]:
    rows: list[dict] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            cleaned = line.strip()
            if cleaned:
                rows.append(json.loads(cleaned))
    return rows


def _prepare_eval_storage() -> tuple[QdrantStorage, dict[str, dict]]:
    storage = QdrantStorage(url="local", collection=EVAL_COLLECTION)
    if storage.client.collection_exists(EVAL_COLLECTION):
        storage.client.delete_collection(EVAL_COLLECTION)
    storage.client.create_collection(
        collection_name=EVAL_COLLECTION,
        vectors_config=VectorParams(size=EMBEDDING_DIM, distance=Distance.COSINE),
    )

    doc_summary: dict[str, dict] = {}
    for file_path in sorted(DOCS_DIR.iterdir()):
        if not file_path.is_file() or file_path.name.startswith("."):
            continue
        items, used_ocr = load_and_chunk_with_status(str(file_path), enable_ocr=True)
        chunks = [it["text"] for it in items]
        vecs = embed_text(chunks)
        ids = [
            str(uuid.uuid5(uuid.NAMESPACE_URL, f"eval:{file_path.name}:{i}"))
            for i in range(len(chunks))
        ]
        payloads = [
            {
                "source": file_path.name,
                "text": items[i]["text"],
                "parent_text": items[i]["parent_text"],
                "page_label": items[i]["page_label"],
            }
            for i in range(len(chunks))
        ]
        storage.upsert(ids=ids, vectors=vecs, payloads=payloads)
        doc_summary[file_path.name] = {"chunks": len(chunks), "used_ocr": used_ocr}

    return storage, doc_summary


def _format_pct(val: float) -> str:
    return f"{val * 100:.1f}%"


def _build_markdown_report(
    dataset: list[dict],
    doc_summary: dict[str, dict],
    results_by_mode: dict[str, list[dict]],
) -> str:
    lines = [
        "# RAGMON Retrieval Evaluation Results",
        "",
        f"- **Tanggal:** {date.today().isoformat()}",
        f"- **Jumlah Pertanyaan:** {len(dataset)}",
        f"- **Model Embedding:** `{EMBED_MODEL_NAME}` ({EMBEDDING_DIM}-d)",
        f"- **top_k:** `{TOP_K}`",
        f"- **score_threshold:** `{SCORE_THRESHOLD}`",
        "- **Koleksi Qdrant:** `eval_documents` (mode lokal/embedded)",
        "",
        "## Ringkasan Dokumen Evaluasi",
        "",
        "| Dokumen | Chunks | OCR Digunakan |",
        "|---|---:|---|",
    ]
    for name, info in sorted(doc_summary.items()):
        lines.append(f"| `{name}` | {info['chunks']} | {'Ya' if info['used_ocr'] else 'Tidak'} |")

    lines.extend(
        [
            "",
            "## Perbandingan Keseluruhan (Vector-Only vs Hybrid)",
            "",
            "| Mode | Pertanyaan | Hit@1 | Hit@3 | Hit@5 | MRR@5 |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for mode_label, mode_key in [("Vector-Only", "vector"), ("Hybrid (Vector + BM25)", "hybrid")]:
        m = compute_retrieval_metrics(results_by_mode[mode_key])
        lines.append(
            f"| {mode_label} | {m['count']} | {_format_pct(m['hit@1'])} | "
            f"{_format_pct(m['hit@3'])} | {_format_pct(m['hit@5'])} | {m['mrr@5']:.3f} |"
        )

    lines.extend(
        [
            "",
            "## Breakdown per Tipe Pertanyaan",
            "",
            "| Tipe | Mode | Pertanyaan | Hit@1 | Hit@3 | Hit@5 | MRR@5 |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
    )
    types_present = sorted({row["type"] for row in dataset})
    for qtype in types_present:
        for mode_label, mode_key in [("Vector-Only", "vector"), ("Hybrid", "hybrid")]:
            subset = [r for r in results_by_mode[mode_key] if r["type"] == qtype]
            m = compute_retrieval_metrics(subset)
            lines.append(
                f"| `{qtype}` | {mode_label} | {m['count']} | {_format_pct(m['hit@1'])} | "
                f"{_format_pct(m['hit@3'])} | {_format_pct(m['hit@5'])} | {m['mrr@5']:.3f} |"
            )

    lines.append("")
    return "\n".join(lines)


def main() -> None:
    dataset = _load_dataset(DATASET_PATH)
    storage, doc_summary = _prepare_eval_storage()

    queries = [row["question"] for row in dataset]
    query_vecs = embed_text(queries)

    results_by_mode: dict[str, list[dict]] = defaultdict(list)
    for mode in ("vector", "hybrid"):
        for row, q_vec in zip(dataset, query_vecs):
            found = storage.search(
                query_vector=q_vec,
                top_k=TOP_K,
                query_text=row["question"],
                score_threshold=SCORE_THRESHOLD,
                mode=mode,
            )
            results_by_mode[mode].append(
                {
                    "id": row["id"],
                    "type": row["type"],
                    "source_id": row["source_id"],
                    "gold_pages": row["gold_pages"],
                    "evidences": found["evidences"],
                }
            )

    report = _build_markdown_report(dataset, doc_summary, results_by_mode)
    RESULTS_PATH.write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
