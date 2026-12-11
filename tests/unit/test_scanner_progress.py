from dirseek.indexer.scanner import scan_source


def test_scan_progress_reports_directories_and_files(tmp_path):
    subdir = tmp_path / "Documents"
    subdir.mkdir()

    (tmp_path / "biljeske.txt").write_text("Tekst", encoding="utf-8")
    (subdir / "skripta.pdf").write_bytes(b"pdf")
    (subdir / "slika.png").write_bytes(b"png")

    events = []

    result = scan_source(
        tmp_path,
        on_progress=lambda directories, files, path: events.append(
            (directories, files, path)
        ),
    )

    assert result.complete
    assert len(result.files) == 2
    assert len(events) == 2
    assert events[-1][0] == 2
    assert events[-1][1] == 2


def test_scan_without_callback_still_works(tmp_path):
    (tmp_path / "test.txt").write_text("Test", encoding="utf-8")

    result = scan_source(tmp_path)

    assert result.complete
    assert len(result.files) == 1


def test_scan_progress_skips_hidden_directories(tmp_path):
    hidden = tmp_path / ".cache"
    hidden.mkdir()

    (hidden / "ignored.txt").write_text("Cache", encoding="utf-8")
    (tmp_path / "visible.txt").write_text("Tekst", encoding="utf-8")

    events = []

    result = scan_source(
        tmp_path,
        on_progress=lambda directories, files, path: events.append(
            (directories, files, path)
        ),
    )

    assert result.complete
    assert len(result.files) == 1
    assert events[-1][0] == 1
    assert events[-1][1] == 1
