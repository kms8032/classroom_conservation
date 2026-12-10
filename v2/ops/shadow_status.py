"""
그림자 운영이 잘 돌고 있는지 한눈에 본다 (DB를 읽기만 함, 운영 중에 실행해도 됨).

보여 주는 것
- 서비스 상태 (systemd classroom-shadow)
- 강의실별 마지막 판정 시각: 1분 넘게 지났으면 멈춘 것
- 최근 1시간 판정 수 (10초 간격이면 약 360번), 빠진 카메라가 있던 판정 비율
- 지금 재실·조명·감시 상태, 오늘 알림 목록
- 오늘 기록이 2분 넘게 끊긴 구간 (WSL 재시작·프로세스 재시작 등)

실행 (v2 폴더에서):
    uv run python -m ops.shadow_status
"""

import sqlite3
import subprocess
from datetime import datetime, timedelta

from storage import DB_PATH

GAP = timedelta(minutes=2)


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


def main() -> None:
    now = datetime.now()
    today = f"{now:%Y-%m-%d} 00:00:00"
    hour_ago = f"{now - timedelta(hours=1):%Y-%m-%d %H:%M:%S}"
    conn = sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True)

    print(f"지금 {now:%m-%d %H:%M:%S} · 서비스: {service_state()}\n")
    rooms = [r for (r,) in conn.execute("SELECT DISTINCT room FROM observations WHERE at >= ? ORDER BY room", (today,))]
    for room in rooms:
        last = conn.execute("SELECT at, people, presence, light, watching, missing FROM observations"
                            " WHERE room = ? ORDER BY at DESC LIMIT 1", (room,)).fetchone()
        n, incomplete = conn.execute("SELECT COUNT(*), SUM(missing != '[]') FROM observations WHERE room = ? AND at >= ?",
                                     (room, hour_ago)).fetchone()
        late = now - parse(last[0])
        state = "정상" if late <= timedelta(minutes=1) else f"⚠ {int(late.total_seconds() // 60)}분째 기록 없음"
        print(f"[{room}호] {state}")
        print(f"  마지막 판정 {last[0][11:]} · 사람 {last[1]}명 · 재실 {last[2]} · 조명 {last[3]} · 감시 {'중' if last[4] else '밖'}"
              f" · 빠진 카메라 {last[5]}")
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
