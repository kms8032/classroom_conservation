"""쌓이는 기록(SQLite). 쓰는 코드는 RecordStore 한 곳에만."""

from .record_store import DB_PATH, RecordStore

__all__ = ["DB_PATH", "RecordStore"]
