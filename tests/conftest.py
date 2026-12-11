import pytest


@pytest.fixture(autouse=True)
def _fresh_session(monkeypatch):
    from dirseek.cli import session

    monkeypatch.setattr(session, "current", session.Session())


@pytest.fixture(autouse=True)
def _no_ollama(request, monkeypatch):
    if request.node.get_closest_marker("ollama") is None:
        monkeypatch.setattr("dirseek.cli.models.load_judge", lambda settings: None)
