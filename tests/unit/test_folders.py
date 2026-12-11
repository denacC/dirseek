import pytest

from dirseek import folders
from dirseek.db import init_db

NOW = "2026-01-01T00:00:00+00:00"


@pytest.fixture
def conn(tmp_path):
    connection = init_db(tmp_path / "dirseek.db")
    with connection:
        connection.execute(
            "INSERT INTO sources (root_path, created_at) VALUES ('/docs', ?)", (NOW,)
        )
    yield connection
    connection.close()


def add_document(conn, path, indexed_at=NOW):
    with conn:
        return conn.execute(
            "INSERT INTO documents (source_id, source_path, filename, extension, size_bytes,"
            " mtime_ns, status, indexed_at) VALUES (1, ?, ?, '.pdf', 1, 1, 'indexed', ?)",
            (path, path.rsplit("/", 1)[-1], indexed_at),
        ).lastrowid


def result(path, score=0.5):
    return {"source_path": path, "filename": path.rsplit("/", 1)[-1], "score": score}


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("  Ekonomija  ", "Ekonomija"),
        ("Ekonomija/2025", "Ekonomija-2025"),
        ("Računarske   mreže", "Računarske mreže"),
    ],
)
def test_clean_name(raw, expected):
    assert folders.clean_name(raw) == expected


@pytest.mark.parametrize("raw", ["", "   ", ".", ".."])
def test_clean_name_rejects_invalid(raw):
    with pytest.raises(folders.FolderError):
        folders.clean_name(raw)


def test_clean_name_limits_bytes():
    assert len(folders.clean_name("ž" * 300).encode()) <= folders.MAX_NAME_BYTES


def test_save_folder_stores_results_with_unique_names(conn):
    add_document(conn, "/docs/a/Skripta.pdf")
    add_document(conn, "/docs/b/Skripta.pdf")
    add_document(conn, "/docs/c/Skripta.pdf")

    folder = folders.save_folder(
        conn,
        "Ekonomija",
        "Ekonomija",
        10,
        None,
        [result("/docs/a/Skripta.pdf", 0.9), result("/docs/b/Skripta.pdf"), result("/docs/c/Skripta.pdf")],
    )

    names = [entry.name for entry in folders.entries(conn, folder.id)]
    assert names == ["Skripta.pdf", "Skripta (2).pdf", "Skripta (3).pdf"]
    assert folder.query == "Ekonomija"
    assert folder.limit == 10


def test_save_folder_skips_unknown_documents(conn):
    add_document(conn, "/docs/a.pdf")
    folder = folders.save_folder(
        conn, "X", "x", 10, None, [result("/docs/a.pdf"), result("/docs/nema.pdf")]
    )
    assert [entry.source_path for entry in folders.entries(conn, folder.id)] == ["/docs/a.pdf"]


def test_save_existing_folder_requires_replace(conn):
    add_document(conn, "/docs/a.pdf")
    folders.save_folder(conn, "X", "x", 10, None, [result("/docs/a.pdf")])

    with pytest.raises(folders.FolderError):
        folders.save_folder(conn, "X", "y", 10, None, [result("/docs/a.pdf")])

    folder = folders.save_folder(conn, "X", "y", 5, 0.2, [result("/docs/a.pdf")], replace=True)
    assert folder.query == "y"
    assert folder.threshold == 0.2
    assert len(folders.list_folders(conn)) == 1


def test_compare_reports_added_and_removed(conn):
    add_document(conn, "/docs/a.pdf")
    add_document(conn, "/docs/b.pdf")
    add_document(conn, "/docs/c.pdf")
    folder = folders.save_folder(
        conn, "X", "x", 10, None, [result("/docs/a.pdf"), result("/docs/b.pdf")]
    )

    diff, fresh = folders.compare(
        conn, folder, [result("/docs/c.pdf", 0.9), result("/docs/a.pdf", 0.8)]
    )

    assert [item["source_path"] for item in diff.added] == ["/docs/c.pdf"]
    assert [entry.source_path for entry in diff.removed] == ["/docs/b.pdf"]
    assert diff.changed

    folders.apply_update(conn, folder, fresh)
    assert [entry.source_path for entry in folders.entries(conn, folder.id)] == [
        "/docs/c.pdf",
        "/docs/a.pdf",
    ]


def test_update_keeps_existing_exposed_names(conn):
    add_document(conn, "/docs/a/Skripta.pdf")
    add_document(conn, "/docs/b/Skripta.pdf")
    folder = folders.save_folder(
        conn, "X", "x", 10, None, [result("/docs/b/Skripta.pdf"), result("/docs/a/Skripta.pdf")]
    )
    before = {entry.source_path: entry.name for entry in folders.entries(conn, folder.id)}

    _, fresh = folders.compare(
        conn, folder, [result("/docs/a/Skripta.pdf", 0.9), result("/docs/b/Skripta.pdf", 0.1)]
    )
    folders.apply_update(conn, folder, fresh)

    after = {entry.source_path: entry.name for entry in folders.entries(conn, folder.id)}
    assert after == before


def test_compare_respects_limit(conn):
    for name in "abc":
        add_document(conn, f"/docs/{name}.pdf")
    folder = folders.save_folder(conn, "X", "x", 2, None, [result("/docs/a.pdf")])

    _, fresh = folders.compare(
        conn, folder, [result("/docs/a.pdf"), result("/docs/b.pdf"), result("/docs/c.pdf")]
    )

    assert len(fresh) == 2


def test_excluded_file_is_not_added_again(conn):
    add_document(conn, "/docs/a.pdf")
    add_document(conn, "/docs/b.pdf")
    folder = folders.save_folder(
        conn, "X", "x", 10, None, [result("/docs/a.pdf"), result("/docs/b.pdf")]
    )

    folders.exclude(conn, "X", "b.pdf")
    assert [entry.name for entry in folders.entries(conn, folder.id)] == ["a.pdf"]
    assert folders.search_limit(conn, folder) == 11

    diff, _ = folders.compare(conn, folder, [result("/docs/a.pdf"), result("/docs/b.pdf")])
    assert not diff.changed


def test_exclude_unknown_file_fails(conn):
    add_document(conn, "/docs/a.pdf")
    folders.save_folder(conn, "X", "x", 10, None, [result("/docs/a.pdf")])
    with pytest.raises(folders.FolderError):
        folders.exclude(conn, "X", "nema.pdf")


def test_deleted_document_disappears_from_folder(conn):
    document_id = add_document(conn, "/docs/a.pdf")
    folder = folders.save_folder(conn, "X", "x", 10, None, [result("/docs/a.pdf")])
    with conn:
        conn.execute("DELETE FROM documents WHERE id = ?", (document_id,))
    assert folders.entries(conn, folder.id) == []


def test_list_folders_counts_pending_documents(conn):
    add_document(conn, "/docs/a.pdf")
    folders.save_folder(conn, "X", "x", 10, None, [result("/docs/a.pdf")])
    add_document(conn, "/docs/novi.pdf", indexed_at="2999-01-01T00:00:00+00:00")

    [folder] = folders.list_folders(conn)

    assert folder.count == 1
    assert folder.pending == 1


def test_rename_and_remove_folder(conn):
    add_document(conn, "/docs/a.pdf")
    folders.save_folder(conn, "X", "x", 10, None, [result("/docs/a.pdf")])
    folders.save_folder(conn, "Y", "y", 10, None, [result("/docs/a.pdf")])

    with pytest.raises(folders.FolderError):
        folders.rename_folder(conn, "X", "Y")

    assert folders.rename_folder(conn, "X", "Z/1") == "Z-1"
    folders.remove_folder(conn, "Y")

    assert folders.folder_names(conn) == ["Z-1"]
    with pytest.raises(folders.FolderError):
        folders.remove_folder(conn, "Y")
