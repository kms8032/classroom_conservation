"""
SQLite에 쓰는 코드는 이 클래스 한 곳에만 둔다 (CLAUDE.md 데이터 저장 규칙).

- WAL 모드: 운영 루프가 쓰는 동안 분석 스크립트가 같은 DB를 읽어도 막히지 않게
- 값은 항상 ? 자리표시자로 넣는다 (문자열 이어 붙이기로 SQL을 만들지 않음)
- 판정 코드는 이 클래스를 모른다. 운영 루프가 판정 결과를 받아 여기에 넘긴다
"""

import json
import sqlite3
from datetime import datetime
from pathlib import Path

from presence.alerts import Alert
from storage.schema import ADDED_COLUMNS, SCHEMA

DB_PATH = Path(__file__).resolve().parent.parent / "data" / "classroom.db"


def ts(t: datetime) -> str:
    return t.strftime("%Y-%m-%d %H:%M:%S")


def to_json(value) -> str:
    # 시각·튜플이 섞인 details도 저장되게 (datetime → 문자열)
    return json.dumps(value, ensure_ascii=False, default=lambda v: ts(v) if isinstance(v, datetime) else str(v))


class RecordStore:
    def __init__(self, path: Path | str = DB_PATH):
        self.path = Path(path)
        if str(path) != ":memory:":
            self.path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(path))
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.executescript(SCHEMA)
        self._add_missing_columns()

    def _add_missing_columns(self) -> None:
        for table, columns in ADDED_COLUMNS.items():
            have = {row[1] for row in self.conn.execute(f"PRAGMA table_info({table})")}
            for name, sql_type in columns:
                if name not in have:   # 이름은 코드에 고정된 값이라 문자열로 넣어도 안전하다
                    self.conn.execute(f"ALTER TABLE {table} ADD COLUMN {name} {sql_type}")
        self.conn.commit()

    def close(self) -> None:
        self.conn.close()

    # ──────────────────────────────────────────────
    def start_run(self, room: str, started_at: datetime, mode: str, settings: dict, git_commit: str | None) -> int:
        cur = self.conn.execute(
            "INSERT INTO runs (room, started_at, mode, settings, git_commit) VALUES (?, ?, ?, ?, ?)",
            (room, ts(started_at), mode, to_json(settings), git_commit))
        self.conn.commit()
        return cur.lastrowid

    def add_observation(self, run_id: int, room: str, at: datetime, people: int, missing: list[str],
                        light_raw: str, light: str, presence: str, watching: bool, elapsed_ms: int | None,
                        headcount: int | None = None, headcount_detail: dict | None = None) -> None:
        self.conn.execute(
            "INSERT INTO observations (run_id, room, at, people, missing, light_raw, light, presence, watching, elapsed_ms,"
            " headcount, headcount_detail) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (run_id, room, ts(at), people, to_json(missing), light_raw, light, presence, int(watching), elapsed_ms,
             headcount, to_json(headcount_detail) if headcount_detail is not None else None))
        self.conn.commit()

    def add_state_change(self, run_id: int, room: str, at: datetime, target: str, before: str, after: str) -> None:
        self.conn.execute(
            "INSERT INTO state_changes (run_id, room, at, target, before, after) VALUES (?, ?, ?, ?, ?, ?)",
            (run_id, room, ts(at), target, before, after))
        self.conn.commit()

    def add_alert(self, run_id: int, alert: Alert, sent: bool, image_dir: str | None = None) -> None:
        self.conn.execute(
            "INSERT INTO alerts (run_id, room, at, kind, message, details, sent, image_dir) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (run_id, alert.room, ts(alert.at), alert.kind.value, alert.message, to_json(alert.details), int(sent), image_dir))
        self.conn.commit()
