from pathlib import Path
import uuid

from docx import Document
from fastapi.testclient import TestClient
import pytest

import ai_engine
import data_loader
from data_loader import EMBED_MODEL_NAME, embed_text, load_and_chunk_file, load_and_chunk_with_status
import main
from streamlit_app import _export_chat_markdown, _poll_run_output
from vector_db import QdrantStorage


def test_load_and_chunk_file_multiformat(tmp_path: Path) -> None:
    txt_file = tmp_path / "sample.txt"
    txt_file.write_text("RAGMON membaca file teks biasa.", encoding="utf-8")

    md_file = tmp_path / "sample.md"
    md_file.write_text("# Judul\nKonten markdown untuk diindeks.", encoding="utf-8")

    docx_file = tmp_path / "sample.docx"
    doc = Document()
    doc.add_paragraph("Paragraf Word untuk RAGMON.")
    doc.save(str(docx_file))

    assert len(load_and_chunk_file(str(txt_file))) == 1
    assert len(load_and_chunk_file(str(md_file))) == 1
    assert len(load_and_chunk_file(str(docx_file))) == 1


def test_load_and_chunk_unsupported_extension(tmp_path: Path) -> None:
    bad_file = tmp_path / "data.csv"
    bad_file.write_text("a,b\n1,2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Format file tidak didukung"):
        load_and_chunk_file(str(bad_file))


def test_embed_text_shape_and_empty() -> None:
    assert embed_text([]) == []
    vectors = embed_text(["halo dunia"])
    assert len(vectors) == 1
    assert len(vectors[0]) == 384
    assert EMBED_MODEL_NAME == "BAAI/bge-small-en-v1.5"


def test_qdrant_hybrid_filter_and_delete(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("QDRANT_URL", "")
    # Gunakan path sementara agar test tidak menyentuh data Qdrant utama
    from qdrant_client import QdrantClient

    storage = QdrantStorage.__new__(QdrantStorage)
    storage.client = QdrantClient(path=str(tmp_path / "qdrant"))
    storage.collection = "documents_pytest"
    from qdrant_client.models import Distance, VectorParams

    storage.client.create_collection(
        collection_name=storage.collection,
        vectors_config=VectorParams(size=384, distance=Distance.COSINE),
    )

    docs = [
        "Ringkasan arsitektur sistem dan deployment.",
        "Kode error ERR_QDRANT_503 terjadi ketika upsert timeout.",
    ]
    vecs = embed_text(docs)
    ids = [str(uuid.uuid4()), str(uuid.uuid4())]
    storage.upsert(
        ids=ids,
        vectors=vecs,
        payloads=[
            {"source": "arch.md", "text": docs[0], "parent_text": docs[0], "page_label": ""},
            {"source": "errors.txt", "text": docs[1], "parent_text": "PARENT: " + docs[1], "page_label": "2"},
        ],
    )

    assert storage.list_sources() == ["arch.md", "errors.txt"]
    assert storage.get_source_stats() == [
        {"source": "arch.md", "chunks": 1},
        {"source": "errors.txt", "chunks": 1},
    ]
    previews = storage.preview_source("errors.txt", limit=2)
    assert len(previews) == 1
    assert previews[0]["text"].startswith("PARENT:")

    q_vec = embed_text(["ERR_QDRANT_503"])[0]
    hybrid_res = storage.search(q_vec, top_k=2, query_text="ERR_QDRANT_503")
    assert hybrid_res["evidences"][0]["source"] == "errors.txt"
    assert hybrid_res["evidences"][0]["text"].startswith("PARENT:")
    assert hybrid_res["evidences"][0]["page_label"] == "2"
    assert hybrid_res["evidences"][0]["keyword_score"] > 0

    filtered_res = storage.search(q_vec, top_k=2, source_filters=["arch.md"])
    assert filtered_res["sources"] == ["arch.md"]

    storage.delete_by_source("arch.md")
    assert storage.list_sources() == ["errors.txt"]


def test_fastapi_endpoints(monkeypatch: pytest.MonkeyPatch) -> None:
    class FakeStorage:
        deleted: list[str] = []

        def list_sources(self) -> list[str]:
            return ["guide.pdf", "notes.md"]

        def delete_by_source(self, source_id: str) -> None:
            self.deleted.append(source_id)

    fake = FakeStorage()
    monkeypatch.setattr(main, "QdrantStorage", lambda: fake)

    client = TestClient(main.app)
    assert client.get("/health").json() == {"status": "ok"}
    assert client.get("/sources").json() == {"sources": ["guide.pdf", "notes.md"]}
    res = client.delete("/sources/guide.pdf")
    assert res.status_code == 200
    assert res.json() == {"deleted": "guide.pdf"}
    assert fake.deleted == ["guide.pdf"]


def test_export_chat_markdown() -> None:
    md = _export_chat_markdown([
        {"role": "user", "content": "Apa poin utamanya?", "sources": []},
        {
            "role": "assistant",
            "content": "Poin utamanya adalah orkestrasi Inngest.",
            "sources": ["guide.pdf"],
            "evidences": [{"source": "guide.pdf", "page_label": "3", "score": 0.91, "text": "Inngest menangani retry."}],
        },
    ])
    assert "# RAGMON Chat Export" in md
    assert "## User" in md
    assert "## Mon-chan" in md
    assert "`guide.pdf` (Hal. 3)" in md
    assert "91.0%" in md


def test_resolve_api_key_gemini_and_cli_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    assert ai_engine.resolve_api_key() == ("", "gemini-cli")

    monkeypatch.setenv("GEMINI_API_KEY", "AIzaTest123")
    assert ai_engine.resolve_api_key() == ("AIzaTest123", "gemini")
    assert ai_engine.resolve_api_key("AIzaCustom") == ("AIzaCustom", "gemini")


def test_generate_with_ai_gemini_failover_and_401(monkeypatch: pytest.MonkeyPatch) -> None:
    class FakeResp:
        def __init__(self, status_code: int, body: dict | None = None, text: str = "") -> None:
            self.status_code = status_code
            self._body = body or {}
            self.text = text
            self.ok = 200 <= status_code < 300

        def json(self) -> dict:
            return self._body

    calls: list[str] = []

    def fake_gemini(api_key, model, system_instruction, user_prompt, timeout_s, json_output=False):
        calls.append(model)
        if model == "gemini-flash-latest":
            return FakeResp(429, text="rate limit")
        return FakeResp(
            200,
            body={"candidates": [{"content": {"parts": [{"text": "Halo Senpai!"}]}}]},
        )

    monkeypatch.setattr(ai_engine, "resolve_gemini_models", lambda key: ["gemini-flash-latest", "gemini-flash-lite-latest"])
    monkeypatch.setattr(ai_engine, "_call_gemini_rest", fake_gemini)
    text, prov, mod = ai_engine.generate_with_ai("sys", "user", api_key="AIza-test")
    assert text == "Halo Senpai!"
    assert prov == "gemini"
    assert mod == "gemini-flash-lite-latest"
    assert calls == ["gemini-flash-latest", "gemini-flash-lite-latest"]

    def fake_401(*args, **kwargs):
        return FakeResp(401, text="invalid key")

    monkeypatch.setattr(ai_engine, "_call_gemini_rest", fake_401)
    with pytest.raises(RuntimeError, match="tidak valid"):
        ai_engine.generate_with_ai("sys", "user", api_key="AIza-bad")


def test_poll_run_output_waits_for_ended_at(monkeypatch: pytest.MonkeyPatch) -> None:
    import streamlit_app

    responses = iter([
        {"data": [{"status": "Completed", "ended_at": None}]},
        {"data": [{"status": "Completed", "ended_at": "2026-11-25T09:49:56Z", "output": {"answer": "OK"}}]},
    ])

    class FakeResp:
        def __init__(self, payload: dict) -> None:
            self._payload = payload

        def raise_for_status(self) -> None:
            pass

        def json(self) -> dict:
            return self._payload

    monkeypatch.setattr(streamlit_app.requests, "get", lambda *a, **kw: FakeResp(next(responses)))
    out = _poll_run_output("evt-1", timeout_s=5.0, poll_interval_s=0.01)
    assert out == {"answer": "OK"}


def test_scanned_pdf_detection_and_ocr_fallback(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pdf_file = tmp_path / "scan.pdf"
    pdf_file.write_bytes(b"%PDF-1.4\n%%EOF\n")

    class EmptyReader:
        def load_data(self, file: str):
            return []

    monkeypatch.setattr(data_loader, "PDFReader", lambda: EmptyReader())
    monkeypatch.setattr(
        data_loader,
        "_ocr_pdf",
        lambda path: [{"text": "Hasil OCR halaman 1", "page_label": "1"}],
    )

    items_no_ocr, used_no_ocr = load_and_chunk_with_status(str(pdf_file), enable_ocr=False)
    assert items_no_ocr == []
    assert used_no_ocr is False

    items_ocr, used_ocr = load_and_chunk_with_status(str(pdf_file), enable_ocr=True)
    assert used_ocr is True
    assert items_ocr == [{"text": "Hasil OCR halaman 1", "page_label": "1"}]


def test_parent_child_chunking_splits_long_text(tmp_path: Path) -> None:
    long_file = tmp_path / "long.txt"
    paragraph = "RAGMON mendukung parent-child chunking untuk menjaga konteks tetap utuh. " * 25
    long_file.write_text(paragraph, encoding="utf-8")

    items, used_ocr = load_and_chunk_with_status(str(long_file))
    assert used_ocr is False
    assert len(items) > 1
    assert all(len(it["parent_text"]) >= len(it["text"]) for it in items)


def test_full_collection_bm25_rescue_and_score_threshold(tmp_path: Path) -> None:
    from qdrant_client import QdrantClient
    from qdrant_client.models import Distance, VectorParams

    storage = QdrantStorage.__new__(QdrantStorage)
    storage.client = QdrantClient(path=str(tmp_path / "qdrant_bm25"))
    storage.collection = "documents_bm25_test"
    storage.client.create_collection(
        collection_name=storage.collection,
        vectors_config=VectorParams(size=384, distance=Distance.COSINE),
    )

    # Buat 25 vektor filler dengan kemiripan sedang (cos ~ 0.30 terhadap query_vec)
    # agar mendominasi top-20 dense search, dan 1 dokumen target dengan kemiripan rendah (cos ~ 0.10)
    # namun memiliki kata kunci persis ZXQ_7788.
    query_vec = [1.0] + [0.0] * 383
    filler_vec = [0.3, (1.0 - 0.3**2) ** 0.5] + [0.0] * 382
    target_vec = [0.1, 0.0, (1.0 - 0.1**2) ** 0.5] + [0.0] * 381
    ids = [str(uuid.uuid4()) for _ in range(26)]
    vectors = [filler_vec] * 25 + [target_vec]
    payloads = [
        {"source": "filler.txt", "text": f"Catatan umum bagian {i}", "parent_text": f"Catatan umum bagian {i}", "page_label": ""}
        for i in range(25)
    ] + [
        {
            "source": "target.txt",
            "text": "Kode khusus ZXQ_7788 wajib dicantumkan pada lampiran.",
            "parent_text": "Kode khusus ZXQ_7788 wajib dicantumkan pada lampiran.",
            "page_label": "5",
        }
    ]
    storage.upsert(ids=ids, vectors=vectors, payloads=payloads)

    # Dense top-20 hanya berisi filler.txt, namun BM25 full-collection harus menyelamatkan target.txt.
    res = storage.search(query_vec, top_k=2, query_text="ZXQ_7788")
    sources_found = [ev["source"] for ev in res["evidences"]]
    assert "target.txt" in sources_found

    # Score threshold tinggi harus menyaring hasil yang tidak relevan
    empty_res = storage.search(query_vec, top_k=2, query_text="ZXQ_7788", score_threshold=0.99)
    assert empty_res["contexts"] == []
    assert empty_res["sources"] == []
    assert empty_res["evidences"] == []


def test_rewrite_search_query_with_history_and_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    called = False

    def fake_gen(system_instruction, user_prompt, api_key=None, timeout_s=25.0):
        nonlocal called
        called = True
        assert "Inngest" in user_prompt
        return "Apa fungsi Inngest di arsitektur RAGMON?", "openai", "gpt-4o-mini"

    monkeypatch.setattr(ai_engine, "generate_with_ai", fake_gen)

    # Tanpa riwayat -> tidak memanggil LLM
    assert ai_engine.rewrite_search_query("Apa itu RAGMON?", []) == "Apa itu RAGMON?"
    assert called is False

    # Dengan riwayat -> menulis ulang kueri
    history = [
        {"role": "user", "content": "Jelaskan komponen Inngest di RAGMON."},
        {"role": "assistant", "content": "Inngest menangani orkestrasi event."},
    ]
    rewritten = ai_engine.rewrite_search_query("Apa fungsinya?", history)
    assert called is True
    assert rewritten == "Apa fungsi Inngest di arsitektur RAGMON?"

    # Jika LLM gagal -> fallback aman ke pertanyaan asli
    def fail_gen(*args, **kwargs):
        raise RuntimeError("timeout")

    monkeypatch.setattr(ai_engine, "generate_with_ai", fail_gen)
    assert ai_engine.rewrite_search_query("Apa fungsinya?", history) == "Apa fungsinya?"


def test_i18n_keys_parity_and_english_export() -> None:
    import i18n

    assert set(i18n.TRANSLATIONS["id"].keys()) == set(i18n.TRANSLATIONS["en"].keys())
    assert "Upload" in i18n.t("initial_greeting", "en")
    assert "Upload" in i18n.t("initial_greeting", "id")

    md_en = _export_chat_markdown(
        [
            {"role": "user", "content": "What is the main point?", "sources": []},
            {
                "role": "assistant",
                "content": "It uses Inngest.",
                "sources": ["guide.pdf"],
                "evidences": [{"source": "guide.pdf", "page_label": "3", "score": 0.91, "text": "Inngest handles retries."}],
            },
        ],
        lang="en",
    )
    assert "**Sources:**" in md_en
    assert "**Citation Evidence:**" in md_en
    assert "`guide.pdf` (p. 3)" in md_en


def test_eval_compute_retrieval_metrics() -> None:
    from eval.run_eval import compute_retrieval_metrics

    synthetic_records = [
        # Hit di rank 1
        {
            "source_id": "docA.pdf",
            "gold_pages": ["2"],
            "evidences": [
                {"source": "docA.pdf", "page_label": "2"},
                {"source": "docA.pdf", "page_label": "3"},
            ],
        },
        # Hit di rank 3 (sumber sama tapi halaman salah di rank 1, sumber beda di rank 2)
        {
            "source_id": "docB.pdf",
            "gold_pages": ["4", "5"],
            "evidences": [
                {"source": "docB.pdf", "page_label": "1"},
                {"source": "docA.pdf", "page_label": "4"},
                {"source": "docB.pdf", "page_label": "5"},
            ],
        },
        # Miss (tidak ada yang cocok)
        {
            "source_id": "docC.pdf",
            "gold_pages": ["1"],
            "evidences": [
                {"source": "docA.pdf", "page_label": "1"},
            ],
        },
    ]
    metrics = compute_retrieval_metrics(synthetic_records)
    assert metrics["count"] == 3
    assert metrics["hit@1"] == pytest.approx(1 / 3)
    assert metrics["hit@3"] == pytest.approx(2 / 3)
    assert metrics["hit@5"] == pytest.approx(2 / 3)
    assert metrics["mrr@5"] == pytest.approx((1.0 + 1 / 3 + 0.0) / 3)
