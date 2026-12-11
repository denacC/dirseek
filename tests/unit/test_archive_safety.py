from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import pytest

from dirseek.indexer.extractors import SkipReason, extract_text


@pytest.mark.parametrize("extension", [".docx", ".pptx", ".odt", ".odp"])
def test_invalid_xml_archive_does_not_crash(
    tmp_path: Path,
    extension: str,
) -> None:
    path = tmp_path / f"invalid{extension}"

    with ZipFile(path, "w", compression=ZIP_DEFLATED) as archive:
        archive.writestr("content.xml", "<broken><xml>")
        archive.writestr("[Content_Types].xml", "<broken>")

    result = extract_text(path, 50, 200)

    assert not result.ok
    assert result.skip_reason == SkipReason.CORRUPT


@pytest.mark.parametrize("extension", [".docx", ".pptx", ".odt", ".odp"])
def test_oversized_archive_is_skipped(
    tmp_path: Path,
    extension: str,
) -> None:
    path = tmp_path / f"oversized{extension}"

    payload = b"A" * (2 * 1024 * 1024)

    with ZipFile(path, "w", compression=ZIP_DEFLATED) as archive:
        archive.writestr("large-content.xml", payload)

    assert path.stat().st_size < 1024 * 1024

    result = extract_text(path, 1, 200)

    assert not result.ok
    assert result.skip_reason == SkipReason.TOO_LARGE


@pytest.mark.parametrize("extension", [".docx", ".pptx", ".odt", ".odp"])
def test_archive_with_too_many_entries_is_skipped(
    tmp_path: Path,
    extension: str,
) -> None:
    path = tmp_path / f"many_entries{extension}"

    with ZipFile(path, "w", compression=ZIP_DEFLATED) as archive:
        for index in range(10_001):
            archive.writestr(f"entry_{index}.xml", "")

    result = extract_text(path, 50, 200)

    assert not result.ok
    assert result.skip_reason == SkipReason.TOO_LARGE
