import re
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from xml.sax import SAXException
from zipfile import BadZipFile, LargeZipFile, ZipFile

import pymupdf
from docx import Document
from lxml.etree import XMLSyntaxError
from odf import teletype
from odf.opendocument import load
from pptx import Presentation

SUPPORTED_EXTENSIONS = frozenset({
    ".txt",
    ".md",
    ".pdf",
    ".docx",
    ".pptx",
    ".odt",
    ".odp",
})

ARCHIVE_EXTENSIONS = frozenset({
    ".docx",
    ".pptx",
    ".odt",
    ".odp",
})

MAX_ARCHIVE_ENTRIES = 10_000

_INNER_SPACE = re.compile(r"(?<=\S)[^\S\n]+")
_PARAGRAPH_BREAK = re.compile(r"\n[^\S\n]*\n")


class SkipReason(StrEnum):
    UNSUPPORTED = "unsupported"
    TOO_LARGE = "too_large"
    ENCODING = "encoding"
    PASSWORD = "password"
    NO_TEXT = "no_text"
    CORRUPT = "corrupt"
    TOO_MANY_PAGES = "too_many_pages"
    UNREADABLE = "unreadable"


@dataclass(frozen=True)
class ExtractionResult:
    text: str | None = None
    skip_reason: SkipReason | None = None

    @property
    def ok(self) -> bool:
        return self.text is not None


def _normalize_line(line: str) -> str:
    stripped = line.rstrip()
    content = stripped.lstrip()
    indent = "".join(
        "    " if char == "\t" else " "
        for char in stripped[: len(stripped) - len(content)]
    )
    return indent + _INNER_SPACE.sub(" ", content)


def normalize_text(text: str) -> str:
    paragraphs = []
    for paragraph in _PARAGRAPH_BREAK.split(text.replace("\r\n", "\n").replace("\r", "\n")):
        lines = [_normalize_line(line) for line in paragraph.split("\n")]
        lines = [line for line in lines if line.strip()]
        if lines:
            paragraphs.append("\n".join(lines))
    return "\n\n".join(paragraphs)


def _skip(reason: SkipReason) -> ExtractionResult:
    return ExtractionResult(skip_reason=reason)


def _finish(text: str) -> ExtractionResult:
    normalized = normalize_text(text)

    if not normalized:
        return _skip(SkipReason.NO_TEXT)

    return ExtractionResult(text=normalized)


def extract_plain_text(path: Path) -> ExtractionResult:
    try:
        raw = path.read_bytes()
    except OSError:
        return _skip(SkipReason.UNREADABLE)

    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        return _skip(SkipReason.ENCODING)

    return _finish(text)


def extract_pdf(path: Path, max_pages: int) -> ExtractionResult:
    try:
        document = pymupdf.open(path)
    except (pymupdf.FileDataError, ValueError, RuntimeError):
        return _skip(SkipReason.CORRUPT)
    except OSError:
        return _skip(SkipReason.UNREADABLE)

    try:
        if document.needs_pass:
            return _skip(SkipReason.PASSWORD)

        if document.page_count > max_pages:
            return _skip(SkipReason.TOO_MANY_PAGES)

        try:
            parts = [
                block[4]
                for page in document
                for block in page.get_text("blocks", sort=True)
                if block[6] == 0
            ]
        except (pymupdf.FileDataError, RuntimeError):
            return _skip(SkipReason.CORRUPT)
    finally:
        document.close()

    return _finish("\n\n".join(parts))


def check_archive_safety(
    path: Path,
    max_uncompressed_mb: int,
) -> SkipReason | None:
    max_bytes = max_uncompressed_mb * 1024 * 1024

    try:
        with ZipFile(path) as archive:
            members = archive.infolist()

            if len(members) > MAX_ARCHIVE_ENTRIES:
                return SkipReason.TOO_LARGE

            total_size = 0

            for member in members:
                if member.flag_bits & 0x1:
                    return SkipReason.PASSWORD

                total_size += member.file_size

                if total_size > max_bytes:
                    return SkipReason.TOO_LARGE

    except (BadZipFile, LargeZipFile, ValueError):
        return SkipReason.CORRUPT
    except OSError:
        return SkipReason.UNREADABLE

    return None


OFFICE_ERRORS = (
    ValueError,
    KeyError,
    RuntimeError,
    TypeError,
    AttributeError,
    BadZipFile,
    XMLSyntaxError,
    SAXException,
)


def _office(read: Callable[[], str]) -> ExtractionResult:
    try:
        return _finish(read())
    except OSError:
        return _skip(SkipReason.UNREADABLE)
    except OFFICE_ERRORS:
        return _skip(SkipReason.CORRUPT)


def _docx_text(path: Path) -> str:
    parts = []
    for block in Document(path).iter_inner_content():
        if hasattr(block, "rows"):
            parts.extend(cell.text for row in block.rows for cell in row.cells)
        else:
            parts.append(block.text)
    return "\n\n".join(parts)


def _pptx_text(path: Path) -> str:
    parts = []
    for slide in Presentation(path).slides:
        for shape in slide.shapes:
            if shape.has_text_frame:
                parts.append(shape.text)
            if shape.has_table:
                parts.extend(cell.text for row in shape.table.rows for cell in row.cells)
    return "\n\n".join(parts)


def extract_docx(path: Path) -> ExtractionResult:
    return _office(lambda: _docx_text(path))


def extract_pptx(path: Path) -> ExtractionResult:
    return _office(lambda: _pptx_text(path))


def extract_odt(path: Path) -> ExtractionResult:
    return _office(lambda: teletype.extractText(load(str(path)).text))


def extract_odp(path: Path) -> ExtractionResult:
    return _office(lambda: teletype.extractText(load(str(path)).presentation))


def extract_text(
    path: Path,
    max_file_size_mb: int,
    max_pdf_pages: int,
) -> ExtractionResult:
    extension = path.suffix.lower()

    if extension not in SUPPORTED_EXTENSIONS:
        return _skip(SkipReason.UNSUPPORTED)

    try:
        size = path.stat().st_size
    except OSError:
        return _skip(SkipReason.UNREADABLE)

    if size > max_file_size_mb * 1024 * 1024:
        return _skip(SkipReason.TOO_LARGE)

    if extension in ARCHIVE_EXTENSIONS:
        reason = check_archive_safety(path, max_file_size_mb)

        if reason is not None:
            return _skip(reason)

    if extension == ".pdf":
        return extract_pdf(path, max_pdf_pages)

    if extension == ".docx":
        return extract_docx(path)

    if extension == ".pptx":
        return extract_pptx(path)

    if extension == ".odt":
        return extract_odt(path)

    if extension == ".odp":
        return extract_odp(path)

    if extension in {".txt", ".md"}:
        return extract_plain_text(path)

    return _skip(SkipReason.UNSUPPORTED)
