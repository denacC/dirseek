import pytest

from dirseek.db import init_db
from dirseek.indexer.scanner import SourceError
from dirseek.sources import add_source, remove_source


def list_sources(conn):
    return conn.execute("SELECT id, root_path, created_at FROM sources ORDER BY id").fetchall()


@pytest.fixture
def conn(tmp_path):
    connection = init_db(tmp_path / "db" / "dirseek.db")
    yield connection
    connection.close()


@pytest.fixture
def root(tmp_path):
    path = tmp_path / "izvori"
    path.mkdir()
    return path.resolve()


def test_add_and_list_sources(conn, root):
    first = root / "a"
    second = root / "b"
    first.mkdir()
    second.mkdir()
    add_source(conn, first)
    add_source(conn, second)
    assert [row["root_path"] for row in list_sources(conn)] == [str(first), str(second)]


def test_duplicate_source_is_rejected(conn, root):
    add_source(conn, root)
    with pytest.raises(SourceError):
        add_source(conn, root)


def test_nested_source_is_rejected(conn, root):
    child = root / "dijete"
    child.mkdir()
    add_source(conn, root)
    with pytest.raises(SourceError):
        add_source(conn, child)


def test_parent_of_existing_source_is_rejected(conn, root):
    child = root / "dijete"
    child.mkdir()
    add_source(conn, child)
    with pytest.raises(SourceError):
        add_source(conn, root)


def test_sibling_with_common_prefix_is_allowed(conn, root):
    first = root / "fakultet"
    second = root / "fakultet2"
    first.mkdir()
    second.mkdir()
    add_source(conn, first)
    add_source(conn, second)
    assert len(list_sources(conn)) == 2


def test_remove_source(conn, root):
    add_source(conn, root)
    assert remove_source(conn, root) is True
    assert list_sources(conn) == []


def test_remove_unknown_source_returns_false(conn, root):
    assert remove_source(conn, root) is False


def test_remove_source_works_when_directory_is_gone(conn, root):
    gone = root / "nestalo"
    gone.mkdir()
    add_source(conn, gone)
    gone.rmdir()
    assert remove_source(conn, gone) is True
