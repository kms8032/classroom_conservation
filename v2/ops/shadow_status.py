"""
그림자 운영이 잘 돌고 있는지 한눈에 본다 (DB를 읽기만 함, 운영 중에 실행해도 됨).

보여 주는 것
- 서비스 상태 (systemd classroom-shadow)
- 강의실별 상태: 기록 멈춤 / 카메라 전체 끊김 / 카메라 일부 빠짐 / 정상
  (기록이 계속 쌓여도 카메라가 전부 끊겼으면 판정은 멈춘 것이다. 12-11 전부 끊긴 304·301호가 "정상"으로 보였던 일)
- 최근 1시간 판정 수 (10초 간격이면 약 360번), 빠진 카메라가 있던 판정 비율
- 지금 재실·조명·감시 상태, 재실 인원(기능 4), 오늘 알림 목록
- 오늘 기록이 2분 넘게 끊긴 구간 (WSL 재시작·프로세스 재시작 등)

실행 (v2 폴더에서):
    uv run python -m ops.shadow_status
"""

import json
import sqlite3
import subprocess
from datetime import datetime, timedelta

from storage import DB_PATH
from stream.camera_info import load_camera_names

GAP = timedelta(minutes=2)
STALE = timedelta(minutes=1)   # 10초 간격이므로 1분 넘게 기록이 없으면 멈춘 것


def parse(text: str) -> datetime:
    return datetime.strptime(text, "%Y-%m-%d %H:%M:%S")


def service_state() -> str:
    try:
        out = subprocess.run(["systemctl", "show", "classroom-shadow", "-p", "ActiveState,ActiveEnterTimestamp,NRestarts"],
                             capture_output=True, text=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        return "확인 불가"
    info = dict(line.split("=", 1) for line in out.strip().splitlines() if "=" in line)
    return f"{info.get('ActiveState')} (시작 {info.get('ActiveEnterTimestamp')}, 자동 재시작 {info.get('NRestarts')}번)"


def room_state(late: timedelta, missing: list[str], total: int, all_down_since: str | None) -> str:
    """마지막 판정 하나로 강의실 상태를 한 줄로 정한다. 심한 것부터 본다.

    - 기록 멈춤: 프로세스가 죽었거나 막힘
    - 카메라 전체 끊김: 기록은 쌓이지만 볼 카메라가 없어 판정은 멈춘 상태
    - 일부 빠짐: 남은 카메라로 판정 중 (5분 넘으면 camera_health가 알림)
    """
    if late > STALE:
        return f"⚠ {int(late.total_seconds() // 60)}분째 기록 없음"
    if total and len(missing) >= total:
        since = f" ({all_down_since[11:16]}부터)" if all_down_since else ""
        return f"⚠ 카메라 전체 끊김{since} → 판정 멈춤"
    if missing:
        return f"△ 카메라 {len(missing)}/{total or '?'}대 빠짐 ({', '.join(missing)})"
    return "정상"


def all_down_since(conn: sqlite3.Connection, room: str, total: int) -> str | None:
    """카메라가 전부 빠진 판정이 언제부터 이어졌는지 (마지막으로 한 대라도 보였던 판정의 다음 판정)."""
    last_ok = conn.execute("SELECT MAX(at) FROM observations WHERE room = ? AND json_array_length(missing) < ?",
                           (room, total)).fetchone()[0]
    return conn.execute("SELECT MIN(at) FROM observations WHERE room = ? AND at > ?",
                        (room, last_ok or "")).fetchone()[0]


def headcount_line(conn, room: str, missing: list[str]) -> str:
    """마지막 판정의 재실 인원(기능 4). 빠진 카메라가 있으면 보이는 카메라 기준이라고 밝힌다."""
    row = conn.execute("SELECT headcount, headcount_detail FROM observations WHERE room = ? ORDER BY at DESC LIMIT 1",
                       (room,)).fetchone()
    if row is None or row[1] is None:
        return "재실 인원: 기록 없음 (인원 계산 전 기록)"
    detail = json.loads(row[1])
    if row[0] is None:
        return f"재실 인원: 계산 안 됨 ({detail.get('error')})"
    zones = ", ".join(f"{k} {v}" for k, v in detail.get("zones", {}).items())
    parts = [f"좌석 {detail.get('seated')}"] + ([zones] if zones else [])
    note = f" · {', '.join(missing)} 없이 센 값" if missing else ""
    return f"재실 인원 {row[0]}명 ({' · '.join(parts)}){note}"


def main() -> None:
    now = datetime.now()
    today = f"{now:%Y-%m-%d} 00:00:00"
    hour_ago = f"{now - timedelta(hours=1):%Y-%m-%d %H:%M:%S}"
    conn = sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True)

    print(f"지금 {now:%m-%d %H:%M:%S} · 서비스: {service_state()}\n")
    # 재실 인원 칸은 12-17에 추가했다. 서비스를 재시작하기 전의 DB에는 칸이 없다 (읽기 전용이라 여기서 만들지 않음)
    has_headcount = "headcount" in {row[1] for row in conn.execute("PRAGMA table_info(observations)")}
    rooms = [r for (r,) in conn.execute("SELECT DISTINCT room FROM observations WHERE at >= ? ORDER BY room", (today,))]
    for room in rooms:
        last = conn.execute("SELECT at, people, presence, light, watching, missing FROM observations"
                            " WHERE room = ? ORDER BY at DESC LIMIT 1", (room,)).fetchone()
        n, incomplete = conn.execute("SELECT COUNT(*), SUM(missing != '[]') FROM observations WHERE room = ? AND at >= ?",
                                     (room, hour_ago)).fetchone()
        late = now - parse(last[0])
        missing = json.loads(last[5])
        try:
            total = len(load_camera_names(room))
        except (OSError, KeyError, IndexError):
            total = 0   # 설정을 못 읽으면 "전체 끊김"은 판단하지 않는다
        since = all_down_since(conn, room, total) if total and len(missing) >= total else None
        print(f"[{room}호] {room_state(late, missing, total, since)}")
        print(f"  마지막 판정 {last[0][11:]} · 검출 {last[1]}개(카메라 중복 포함) · 재실 {last[2]} · 조명 {last[3]} · 감시 {'중' if last[4] else '밖'}"
              f" · 빠진 카메라 {last[5]}")
        if has_headcount:
            print("  " + headcount_line(conn, room, missing))
        print(f"  최근 1시간 판정 {n}번 (10초 간격이면 약 360번) · 빠진 카메라가 있던 판정 {incomplete or 0}번")

        times = [parse(t) for (t,) in conn.execute("SELECT at FROM observations WHERE room = ? AND at >= ? ORDER BY at", (room, today))]
        gaps = [(a, b) for a, b in zip(times, times[1:]) if b - a > GAP]
        if gaps:
            print("  오늘 끊긴 구간: " + ", ".join(f"{a:%H:%M}~{b:%H:%M}" for a, b in gaps))
        alerts = conn.execute("SELECT at, kind, message FROM alerts WHERE room = ? AND at >= ? ORDER BY at", (room, today)).fetchall()
        print(f"  오늘 알림 {len(alerts)}건 (보내지 않고 기록만)")
        for at, _, message in alerts[-5:]:
            print(f"    {at[11:]} {message}")
        print()


if __name__ == "__main__":
    main()
