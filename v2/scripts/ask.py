"""
"지금 304호 몇 명이야? 불 켜져 있어?"에 답하는 명령 (그림자 운영 DB를 읽기만 함, 운영 중에 실행해도 됨).

    uv run python -m scripts.ask                         # 기록이 있는 모든 강의실, 지금
    uv run python -m scripts.ask 304                     # 304호만
    uv run python -m scripts.ask 301 --at "2026-12-17 10:00"   # 그 시각(바로 전 판정) 기준

답하는 것 (모두 DB에 이미 있는 값, 새로 판정하지 않음)
- 재실 인원(기능 4)과 최근 1분 인원 범위
  10초마다 세서 한 번짜리 오판이 섞인다 (12-17 301호: 빈 강의실에서 판정 1번만 1명).
  그래서 한 값만 보여 주지 않고 최근 1분(약 6번) 범위를 같이 보여 준다.
- 재실 상태(퇴실 판정)와 그 상태가 언제부터인지
- 조명과 언제부터인지
- 빠진 카메라, 감시 시간인지, 기록이 멈췄는지

판정을 다시 하지 않는 이유: 답이 운영 기록과 달라지면 안 된다 (기능 8과 같은 "사실과 다른 내용 0건").
"""

import argparse
import json
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timedelta

from storage import DB_PATH

RECENT = timedelta(minutes=1)    # 인원 범위를 볼 구간 (10초 간격이면 약 6번)
STALE = timedelta(minutes=1)     # 마지막 판정이 이보다 오래됐으면 "기록 멈춤"
# 재시작하면 재실·조명이 "알 수 없음"에서 다시 시작해 그 직후 상태 변화가 생긴다.
# 이 안의 변화는 "그때부터"가 아니라 "재시작 때 이미 그랬음"이다 (기능 8 RESTART_WINDOW와 같은 2분)
RESTART_WINDOW = timedelta(minutes=2)


def parse_ts(text: str) -> datetime:
    return datetime.strptime(text, "%Y-%m-%d %H:%M:%S")


def ts(t: datetime) -> str:
    return t.strftime("%Y-%m-%d %H:%M:%S")


@dataclass
class RoomAnswer:
    room: str
    at: datetime                      # 답에 쓴 판정 시각
    late: timedelta                   # 물은 시각 - 판정 시각
    presence: str
    run_started: datetime             # 이 판정을 낸 실행(run)의 시작 = 시스템 재시작 시각
    presence_since: datetime | None   # None이면 기록 안에서 바뀐 적 없음
    light: str
    light_since: datetime | None
    watching: bool
    missing: list[str]
    headcount: int | None             # None: 인원 계산 전 기록이거나 계산 실패
    headcount_detail: dict | None
    recent_counts: list[int]          # 최근 1분 인원 (NULL 제외)


def has_headcount(conn: sqlite3.Connection) -> bool:
    return "headcount" in {row[1] for row in conn.execute("PRAGMA table_info(observations)")}


def _since(conn, room: str, target: str, now_value: str, at: datetime) -> datetime | None:
    """확정 상태가 지금 값으로 바뀐 마지막 시각. 상태 변화 표만 본다 (판정을 다시 하지 않음)."""
    row = conn.execute("SELECT at FROM state_changes WHERE room = ? AND target = ? AND after = ? AND at <= ?"
                       " ORDER BY at DESC LIMIT 1", (room, target, now_value, ts(at))).fetchone()
    return parse_ts(row[0]) if row else None


def ask_room(conn: sqlite3.Connection, room: str, at: datetime) -> RoomAnswer | None:
    """at 시각(또는 바로 전)의 판정으로 답을 만든다. 그 전 기록이 없으면 None."""
    count_cols = "headcount, headcount_detail" if has_headcount(conn) else "NULL, NULL"
    row = conn.execute(f"SELECT at, presence, light, watching, missing, {count_cols}, run_id FROM observations"
                       " WHERE room = ? AND at <= ? ORDER BY at DESC LIMIT 1", (room, ts(at))).fetchone()
    if row is None:
        return None
    last = parse_ts(row[0])
    recent = []
    if has_headcount(conn):
        recent = [n for (n,) in conn.execute(
            "SELECT headcount FROM observations WHERE room = ? AND at > ? AND at <= ? AND headcount IS NOT NULL"
            " ORDER BY at", (room, ts(last - RECENT), ts(last)))]
    run_started = parse_ts(conn.execute("SELECT started_at FROM runs WHERE id = ?", (row[7],)).fetchone()[0])
    return RoomAnswer(
        room=room, at=last, late=at - last, run_started=run_started,
        presence=row[1], presence_since=_since(conn, room, "presence", row[1], last),
        light=row[2], light_since=_since(conn, room, "light", row[2], last),
        watching=bool(row[3]), missing=json.loads(row[4]),
        headcount=row[5], headcount_detail=json.loads(row[6]) if row[6] else None,
        recent_counts=recent)


def _when(t: datetime | None, at: datetime, run_started: datetime) -> str:
    if t is None or t < run_started:
        # 이번 실행 안에서 바뀐 기록이 없다 → 언제부터인지 모른다 (이전 실행의 기록은 끊긴 뒤라 이어 쓰지 않음)
        return f" (시스템 재시작 {run_started:%m-%d %H:%M} 뒤 바뀐 기록 없음)"
    if t - run_started <= RESTART_WINDOW:
        return f" (시스템 재시작 {run_started:%H:%M} 때 이미 이 상태, 시작 시각 모름)"
    minutes = int((at - t).total_seconds() // 60)
    day = "" if t.date() == at.date() else f"{t:%m-%d} "
    span = f"{minutes // 60}시간 {minutes % 60}분" if minutes >= 60 else f"{minutes}분"
    return f" ({day}{t:%H:%M}부터, {span}째)"


def render(a: RoomAnswer) -> str:
    lines = [f"[{a.room}호] {a.at:%m-%d %H:%M:%S} 판정 기준"]
    if a.late > STALE:
        lines.append(f"  ⚠ 마지막 판정이 {int(a.late.total_seconds() // 60)}분 전입니다 (기록 멈춤 또는 그 시각 기록 없음)")

    # 인원
    if a.headcount is None:
        reason = (a.headcount_detail or {}).get("error")
        lines.append(f"  인원: 모름 ({'계산 실패: ' + reason if reason else '인원 기록을 시작하기 전 (12-17 12:09 재시작부터 기록)'})")
    else:
        d = a.headcount_detail or {}
        parts = [f"좌석 {d.get('seated')}"] + [f"{k} {v}" for k, v in d.get("zones", {}).items()]
        seats = f", 좌석 번호 {', '.join(d['seats'])}" if d.get("seats") else ""
        lines.append(f"  인원: {a.headcount}명 ({' · '.join(parts)}{seats})")
        if a.recent_counts and min(a.recent_counts) != max(a.recent_counts):
            lines.append(f"        최근 1분 {len(a.recent_counts)}번 판정: {min(a.recent_counts)}~{max(a.recent_counts)}명"
                         f" (가운데 값 {sorted(a.recent_counts)[len(a.recent_counts) // 2]}명)")
        if a.missing:
            lines.append(f"        {', '.join(a.missing)} 없이 센 값 → 실제보다 적을 수 있음")

    lines.append(f"  재실: {a.presence}{_when(a.presence_since, a.at, a.run_started)}")
    lines.append(f"  조명: {a.light}{_when(a.light_since, a.at, a.run_started)}")
    lines.append(f"  감시 시간: {'예' if a.watching else '아니오 (수업 시간대)'}"
                 f" · 빠진 카메라: {', '.join(a.missing) if a.missing else '없음'}")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="강의실 지금 상태 묻기 (그림자 운영 기록을 읽기만 함)")
    parser.add_argument("rooms", nargs="*", help="강의실 번호 (비우면 기록이 있는 모든 강의실)")
    parser.add_argument("--at", help='물을 시각 "YYYY-MM-DD HH:MM[:SS]" (비우면 지금)')
    args = parser.parse_args()

    at = datetime.now()
    if args.at:
        text = args.at if args.at.count(":") == 2 else args.at + ":00"
        at = parse_ts(text)

    conn = sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True)
    rooms = args.rooms or [r for (r,) in conn.execute("SELECT DISTINCT room FROM observations ORDER BY room")]
    for i, room in enumerate(rooms):
        answer = ask_room(conn, room, at)
        print(("\n" if i else "") + (render(answer) if answer else f"[{room}호] {ts(at)} 이전 기록 없음"))


if __name__ == "__main__":
    main()
