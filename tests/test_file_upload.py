import io

import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.file_ingest import FileIngestError, extract_text, normalize_source_id
from app.main import create_app


@pytest.fixture()
def client(tmp_path):
    settings = Settings(
        database_path=str(tmp_path / "files.db"),
        jwt_secret="test-secret-at-least-32-characters",
        seed_demo_data=False,
        max_upload_mb=1.0,
        web_fallback=False,
    )
    app = create_app(settings)
    with TestClient(app) as test_client:
        yield test_client


def upload(client, filename, data, content_type="text/plain", source_id=None):
    form = {}
    if source_id:
        form["sourceId"] = source_id
    return client.post(
        "/api/ingest/file",
        files={"file": (filename, data, content_type)},
        data=form,
    )


def make_docx_bytes(paragraphs):
    from docx import Document

    document = Document()
    for paragraph in paragraphs:
        document.add_paragraph(paragraph)
    buffer = io.BytesIO()
    document.save(buffer)
    return buffer.getvalue()


def make_pdf_bytes(text):
    escaped = text.replace("\\", r"\\").replace("(", r"\(").replace(")", r"\)")
    content = f"BT /F1 24 Tf 72 720 Td ({escaped}) Tj ET".encode("utf-8")
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>",
        b"<< /Length %d >>\nstream\n%s\nendstream" % (len(content), content),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    output = b"%PDF-1.4\n"
    offsets = []
    for index, obj in enumerate(objects, start=1):
        offsets.append(len(output))
        output += f"{index} 0 obj\n".encode() + obj + b"\nendobj\n"
    xref_position = len(output)
    output += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode()
    for offset in offsets:
        output += f"{offset:010d} 00000 n \n".encode()
    output += (
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref_position}\n%%EOF"
    ).encode()
    return output


def test_txt_file_upload_ingests_and_answers(client):
    response = upload(
        client,
        "refund.txt",
        b"Our refund policy allows returns within 14 days of purchase. Refunds are issued within 5 business days.",
        "text/plain",
    )
    assert response.status_code == 200
    assert response.json()["status"] == "ingested"
    assert response.json()["filename"] == "refund.txt"

    queried = client.post("/api/query", json={"query": "What is our refund policy?", "conversationId": "txt-1"})
    assert queried.status_code == 200
    assert queried.json()["intentUsed"] == "RAG_QUERY"
    assert "14 days" in queried.json()["answer"]


def test_markdown_file_upload_ingests(client):
    response = upload(
        client,
        "handbook.md",
        b"# Warranty\n\nWidgets carry a 2 year warranty. Batteries carry a 1 year warranty.\n",
        "text/markdown",
    )
    assert response.status_code == 200
    retrieval = client.get("/api/query/test-retrieval", params={"query": "widget warranty"})
    assert "2 year warranty" in retrieval.text


def test_csv_file_upload_ingests(client):
    response = upload(
        client,
        "products.csv",
        b"sku,product,warranty\nA1,Widget,2 years\nB2,Gadget,6 months\n",
        "text/csv",
    )
    assert response.status_code == 200
    documents = client.get("/api/documents").json()["documents"]
    assert any(item["sourceId"] == "products.csv" for item in documents)


def test_json_file_upload_ingests(client):
    response = upload(
        client,
        "policy.json",
        b'{"refundWindowDays": 14, "note": "Returns within 14 days of purchase"}',
        "application/json",
    )
    assert response.status_code == 200
    retrieval = client.get("/api/query/test-retrieval", params={"query": "refund window days"})
    assert "14" in retrieval.text


def test_log_file_upload_ingests(client):
    response = upload(
        client,
        "payments.log",
        b"ERROR payment failed for order 42; refund queued within 14 days\nINFO retry scheduled\n",
        "text/plain",
    )
    assert response.status_code == 200
    assert response.json()["sourceId"] == "payments.log"


def test_pdf_file_upload_ingests_with_pypdf(client):
    pdf_bytes = make_pdf_bytes("Refund window is 14 days")
    response = upload(client, "refund-policy.pdf", pdf_bytes, "application/pdf")
    assert response.status_code == 200, response.text
    assert response.json()["chunksCreated"] >= 1

    retrieval = client.get("/api/query/test-retrieval", params={"query": "refund window days"})
    assert "14 days" in retrieval.text


def test_docx_file_upload_ingests_with_python_docx(client):
    docx_bytes = make_docx_bytes(
        [
            "Support is available Monday to Friday.",
            "Refunds are issued within 14 days of purchase.",
        ]
    )
    response = upload(
        client,
        "support.docx",
        docx_bytes,
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    )
    assert response.status_code == 200, response.text

    retrieval = client.get("/api/query/test-retrieval", params={"query": "refund days"})
    assert "14 days" in retrieval.text


def test_unsupported_file_extension_rejected(client):
    response = upload(client, "malware.exe", b"MZ\x90\x00 binary", "application/octet-stream")
    assert response.status_code == 400
    assert "Unsupported file type" in response.json()["error"]


def test_empty_file_rejected(client):
    response = upload(client, "empty.txt", b"", "text/plain")
    assert response.status_code == 400
    assert "No readable text" in response.json()["error"]


def test_oversized_file_rejected(tmp_path):
    settings = Settings(
        database_path=str(tmp_path / "small.db"),
        jwt_secret="test-secret-at-least-32-characters",
        max_upload_mb=0.0001,
    )
    app = create_app(settings)
    with TestClient(app) as small_client:
        response = upload(small_client, "big.txt", b"x" * 500, "text/plain")
    assert response.status_code == 413


def test_file_ingest_uses_filename_as_default_source(client):
    response = upload(client, "shipping-rules.txt", b"Shipping takes 3 to 5 business days.")
    assert response.status_code == 200
    assert response.json()["sourceId"] == "shipping-rules.txt"


def test_file_ingest_honors_explicit_source_id(client):
    response = upload(client, "upload.bin.txt", b"Custom source content about returns.", "text/plain", "returns.txt")
    assert response.status_code == 200
    assert response.json()["sourceId"] == "returns.txt"


def test_multiple_files_ingested_one_by_one(client):
    first = upload(client, "a-refund.txt", b"Refunds are available within 14 days.")
    second = upload(client, "b-support.txt", b"Support is available Monday to Friday.")
    assert first.status_code == 200
    assert second.status_code == 200

    documents = client.get("/api/documents").json()["documents"]
    source_ids = {item["sourceId"] for item in documents}
    assert {"a-refund.txt", "b-support.txt"}.issubset(source_ids)


def test_file_ingest_records_event(client):
    upload(client, "event-doc.txt", b"Event sourced refund content within 14 days.")
    events = client.get("/api/events").json()["events"]
    assert any(
        event["topic"] == "document.ingested" and event["payload"].get("filename") == "event-doc.txt"
        for event in events
    )


def test_extract_text_rejects_wrong_extension():
    with pytest.raises(FileIngestError):
        extract_text("archive.zip", b"PK\x03\x04")


def test_normalize_source_id_sanitizes_paths():
    assert normalize_source_id("folder/report.txt", None) == "report.txt"
    assert normalize_source_id("report.txt", "exports/custom.txt") == "custom.txt"
    assert normalize_source_id("..\\..\\evil.txt", None) == "evil.txt"
    assert normalize_source_id("safe.txt", "..\\..\\evil2.txt") == "evil2.txt"
    assert normalize_source_id("", None) == "uploaded-document"


def test_extract_text_handles_common_text_formats():
    assert "hello" in extract_text("a.txt", "hello".encode())
    assert "hello" in extract_text("a.md", b"# hello")
    assert "a,b" in extract_text("a.csv", b"a,b\n1,2")
    assert "refund" in extract_text("a.json", b'{"refund": true}')


def test_blank_inputs_rejected(client):
    assert client.post("/api/query", json={"query": "   "}).status_code == 400
    assert client.post("/api/chat", json={"message": ""}).status_code == 400
    assert client.post("/api/ingest", json={"content": "", "sourceId": "x.txt"}).status_code == 400


def test_require_auth_blocks_then_allows_with_token(tmp_path):
    settings = Settings(
        database_path=str(tmp_path / "auth.db"),
        jwt_secret="test-secret-at-least-32-characters",
        require_auth=True,
    )
    app = create_app(settings)
    with TestClient(app) as auth_client:
        registered = auth_client.post("/api/auth/register", json={"username": "bob", "password": "Passw0rd123"})
        token = registered.json()["token"]
        headers = {"Authorization": f"Bearer {token}"}

        blocked = auth_client.post("/api/query", json={"query": "What is our refund policy?"})
        assert blocked.status_code == 401

        auth_client.post(
            "/api/ingest",
            json={"content": "Our refund policy allows refunds within 14 days of purchase.", "sourceId": "refund.txt"},
            headers=headers,
        )
        allowed = auth_client.post(
            "/api/query",
            json={"query": "What is our refund policy?"},
            headers=headers,
        )
        assert allowed.status_code == 200
        assert "14 days" in allowed.json()["answer"]


def test_short_password_and_username_rejected(client):
    assert client.post("/api/auth/register", json={"username": "ab", "password": "Passw0rd123"}).status_code == 400
    assert client.post("/api/auth/register", json={"username": "alice", "password": "123"}).status_code == 400


def test_direct_general_question_uses_local_fallback_message(client):
    response = client.post(
        "/api/query",
        json={"query": "What is the capital of France?", "conversationId": "general-1"},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["intentUsed"] == "DIRECT_LLM"
    assert body["providerUsed"] == "local-fallback"
    assert "No live LLM provider" in body["answer"]
