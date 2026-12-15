"""
기능 8: SQLite 기록으로 하루 이용 요약을 만든다 (슬랙 전송은 아직 없음 → 화면 출력 + 파일 저장).

실행 (v2 폴더에서):
    uv run python -m scripts.daily_summary --date 2026-12-15              # 12-15 08:30 ~ 12-16 08:30
    uv run python -m scripts.daily_summary --date 2026-12-15 --room 304
결과: data/summary/summary_<날짜>.txt (커밋 안 함)

요약 계산과 글은 summary/daily_summary.py에 있다. 여기는 DB에서 읽어 넘기기만 한다.
"""

import argparse
import json
import re
import sqlite3
from datetime import date, datetime
from pathlib import Path

from presence.alerts import AlertKind
from storage import DB_PATH
from summary.daily_summary import AlertRecord, Period, render, summarize_room

OUT_DIR = Path(__file__).resolve().parent.parent / "data" / "summary"
TS = re.compile(r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}$")


def parse_ts(text: str) -> datetime:
    return datetime.strptime(text, "%Y-%m-%d %H:%M:%S")


def parse_details(text: str) -> dict:
    """details JSON의 시각 문자열을 datetime으로 (RecordStore.to_json이 datetime을 이 형식으로 적었다)."""
    def convert(v):
        if isinstance(v, str) and TS.match(v):
            return parse_ts(v)
        if isinstance(v, list):
            return [convert(x) for x in v]
        return v
    return {k: convert(v) for k, v in json.loads(text).items()}


def load_alerts(conn: sqlite3.Connection, room: str, period: Period) -> list[AlertRecord]:
    rows = conn.execute(
        "SELECT a.at, a.kind, a.message, a.details, r.started_at FROM alerts a JOIN runs r ON r.id = a.run_id"
        " WHERE a.room = ? AND a.at >= ? AND a.at < ? ORDER BY a.at",
        (room, f"{period.start:%Y-%m-%d %H:%M:%S}", f"{period.end:%Y-%m-%d %H:%M:%S}"))
    return [AlertRecord(parse_ts(at), AlertKind(kind), message, parse_details(details), parse_ts(run_started))
            for at, kind, message, details, run_started in rows]


def load_record_times(conn: sqlite3.Connection, room: str, period: Period) -> list[datetime]:
    rows = conn.execute(
        "SELECT at FROM observations WHERE room = ? AND at >= ? AND at < ? ORDER BY at",
        (room, f"{period.start:%Y-%m-%d %H:%M:%S}", f"{period.end:%Y-%m-%d %H:%M:%S}"))
    return [parse_ts(at) for (at,) in rows]


def is_shadow(conn: sqlite3.Connection, room: str, period: Period) -> bool:
    """이 기간에 돈 실행이 모두 그림자 운영인가 (그러면 알림은 실제로 보내지 않았다)."""
    modes = {m for (m,) in conn.execute(
        "SELECT DISTINCT r.mode FROM runs r JOIN observations o ON o.run_id = r.id"
        " WHERE o.room = ? AND o.at >= ? AND o.at < ?",
        (room, f"{period.start:%Y-%m-%d %H:%M:%S}", f"{period.end:%Y-%m-%d %H:%M:%S}"))}
    return modes <= {"shadow"}


def main() -> None:
    parser = argparse.ArgumentParser(description="기능 8 다음 날 이용 요약")
    parser.add_argument("--date", required=True, type=date.fromisoformat, help="요약할 날 (그날 08:30 ~ 다음 날 08:30)")
    parser.add_argument("--room", nargs="+", default=["301", "304"])
    parser.add_argument("--db", type=Path, default=DB_PATH)
    args = parser.parse_args()

    period = Period.of_day(args.date)
    made_at = datetime.now().replace(microsecond=0)   # 판정 코드가 아니라 출력 시각이라 실제 시계를 읽어도 된다
    conn = sqlite3.connect(f"file:{args.db}?mode=ro", uri=True)   # 읽기만 (운영이 쓰는 중이어도 WAL이라 안전)
    summaries = [summarize_room(room, period, load_alerts(conn, room, period), load_record_times(conn, room, period), made_at)
                 for room in args.room]
    shadow = all(is_shadow(conn, room, period) for room in args.room)
    text = render(summaries, made_at, shadow)
    print(text)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / f"summary_{args.date}.txt"
    out.write_text(text + "\n", encoding="utf-8")
    print(f"\n→ {out}")


if __name__ == "__main__":
    main()
