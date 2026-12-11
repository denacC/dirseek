import threading
from dataclasses import dataclass, field


@dataclass
class SearchRecord:
    query: str
    limit: int
    threshold: float | None
    results: list[dict]
    saved: bool = False

    @property
    def key(self) -> tuple[str, int, float | None]:
        return self.query, self.limit, self.threshold


@dataclass
class Session:
    engine: object | None = None
    judge: object | None = None
    interactive: bool = False
    watcher: object | None = None
    searches: list[SearchRecord] = field(default_factory=list)
    apps: list = field(default_factory=list)
    index_lock: threading.Lock = field(default_factory=threading.Lock)

    def remember(
        self, query: str, limit: int, threshold: float | None, results: list[dict]
    ) -> SearchRecord:
        record = SearchRecord(query, limit, threshold, results)
        self.searches = [item for item in self.searches if item.key != record.key]
        self.searches.append(record)
        return record

    def unsaved_searches(self) -> list[SearchRecord]:
        return [item for item in self.searches if item.results and not item.saved]

    def unload_judge(self) -> None:
        if self.judge is not None:
            self.judge.unload()
            self.judge = None


current = Session()
