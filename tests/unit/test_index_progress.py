from dirseek.db import init_db
from dirseek.indexer.indexing import index_all
from dirseek.settings import Settings


def test_index_reports_progress_for_each_document(tmp_path):
    source = tmp_path / "Documents"
    source.mkdir()

    (source / "prvi.txt").write_text(
        "Računarske mreže i protokoli.",
        encoding="utf-8",
    )
    (source / "drugi.txt").write_text(
        "Programiranje u Pythonu.",
        encoding="utf-8",
    )

    settings = Settings(
        config_dir=tmp_path / "config",
        data_dir=tmp_path / "data",
        cache_dir=tmp_path / "cache",
    )

    conn = init_db(settings.db_path)

    try:
        with conn:
            conn.execute(
                """
                INSERT INTO sources (root_path, created_at)
                VALUES (?, ?)
                """,
                (str(source), "2026-01-01T00:00:00Z"),
            )

        scan_events = []
        index_events = []

        report = index_all(
            conn,
            settings,
            on_scan_progress=lambda directories, files, path: (
                scan_events.append((directories, files, path))
            ),
            on_index_progress=lambda completed, total, path: (
                index_events.append((completed, total, path))
            ),
        )

        assert report.added == 2
        assert scan_events
        assert scan_events[-1][1] == 2

        assert len(index_events) == 2
        assert index_events[0][0:2] == (1, 2)
        assert index_events[1][0:2] == (2, 2)

    finally:
        conn.close()
