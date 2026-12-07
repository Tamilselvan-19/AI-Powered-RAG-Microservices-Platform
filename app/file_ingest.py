from __future__ import annotations

import io
import zipfile
from pathlib import Path
from xml.etree import ElementTree

SUPPORTED_EXTENSIONS = {".txt", ".md", ".markdown", ".csv", ".json", ".log", ".pdf", ".docx"}


class FileIngestError(ValueError):
    """Raised when an uploaded file type or content cannot be ingested."""


def _safe_filename(value: str) -> str:
    # Treat both separators as path separators so Windows-style traversal names
    # are sanitized when the app runs on Linux (Render).
    normalized = (value or "").replace("\\", "/")
    return Path(normalized).name


def is_supported(filename: str) -> bool:
    return Path((filename or "").replace("\\", "/")).suffix.lower() in SUPPORTED_EXTENSIONS


def normalize_source_id(filename: str, provided: str | None) -> str:
    candidate = (provided or "").strip()
    if candidate:
        return _safe_filename(candidate) or "uploaded-document"
    return _safe_filename(filename) or "uploaded-document"


def _localname(tag: str) -> str:
    return tag.rsplit("}", 1)[-1] if "}" in tag else tag


def _extract_docx_text(data: bytes) -> str:
    # Primary path: the open-source python-docx library.
    try:
        from docx import Document

        document = Document(io.BytesIO(data))
        parts: list[str] = []
        for paragraph in document.paragraphs:
            if paragraph.text.strip():
                parts.append(paragraph.text.strip())
        for table in document.tables:
            for row in table.rows:
                cells = [" ".join(cell.text.split()) for cell in row.cells if cell.text.strip()]
                if cells:
                    parts.append(" | ".join(cells))
        return "\n".join(parts)
    except ImportError:
        pass
    except Exception as exc:
        raise FileIngestError("Could not read DOCX file") from exc

    # Fallback path: read word/document.xml directly from the DOCX zip package.
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            xml_bytes = archive.read("word/document.xml")
    except Exception as exc:
        raise FileIngestError("Could not read DOCX file") from exc

    try:
        root = ElementTree.fromstring(xml_bytes)
    except Exception as exc:
        raise FileIngestError("Could not parse DOCX document") from exc

    paragraphs: list[str] = []
    for paragraph in root.iter():
        if _localname(paragraph.tag) != "p":
            continue
        texts = [
            element.text
            for element in paragraph.iter()
            if _localname(element.tag) == "t" and element.text
        ]
        if texts:
            paragraphs.append("".join(texts))
    return "\n".join(paragraphs)


def _extract_pdf_text(data: bytes) -> str:
    try:
        from pypdf import PdfReader

        reader = PdfReader(io.BytesIO(data))
        parts: list[str] = []
        for page in reader.pages:
            text = page.extract_text() or ""
            if text.strip():
                parts.append(text.strip())
        return "\n\n".join(parts)
    except Exception as exc:
        raise FileIngestError("Could not read PDF file") from exc


def extract_text(filename: str, data: bytes) -> str:
    extension = Path(filename or "").suffix.lower()
    if extension not in SUPPORTED_EXTENSIONS:
        supported = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise FileIngestError(f"Unsupported file type '{extension or 'unknown'}'. Supported: {supported}")
    if extension == ".pdf":
        return _extract_pdf_text(data)
    if extension == ".docx":
        return _extract_docx_text(data)
    return data.decode("utf-8-sig", errors="replace")
