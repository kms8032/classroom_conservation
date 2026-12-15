"""
그림자 운영 기록(SQLite observations) + 나중에 읽어 온 슬랙 보고로 기능 1·3을 다시 돌려 채점한다.

왜 다시 돌리나
- 그림자 운영 중에는 봇이 없어 보고를 못 봤다 → 기록된 알림은 전부 "보고 없음" 가정이다.
- 판정 입력(10초마다 사람 수·빠진 카메라·조명)은 DB에 그대로 남아 있으므로, 같은 입력에 슬랙 보고를
  게시 시각 순서대로 붙여 다시 돌리면 "봇이 실시간으로 보고를 읽었다면 나갔을 알림"이 그대로 재현된다.
  (판정 코드는 now를 인자로 받고 시계를 읽지 않으므로 가능, CLAUDE.md 코드 작성 규칙)

10분 스냅샷 재생(occupancy_replay.py)과 같은 replay·가짜 누락 함수를 쓰고, 입력만 DB로 바꿨다.
10초 간격이라 스냅샷 재생에서 못 재던 것을 여기서 잰다:
- 기능 1 알림 시간: 마지막 검출 → "확인 요망" (조명 꺼짐, 7분 안 95%) / "10분째 켜짐" (조명 켜짐, 11분 안)
- 기능 3 알림 시간: 첫 검출 → "수업 외 이용 시작" (목표 2분 안)
- 보고 지연 분포: 마지막 검출 → 폐쇄 보고 게시 (보고 인정 범위를 정할 근거, 기능정의서 "실측 후 조정")

어느 실행을 쓰나: 기본은 settings에 max_age가 있는 실행만 (2026-12-10 run 2부터).
run 1은 프레임 유효 시간 2초라 묶음의 38%에 빠진 카메라가 있어 퇴실이 확정될 수 없던 조건이다.

실행 (v2 폴더에서):
    uv run python -m scripts.shadow_replay --room 304 --start 2026-12-10 --end 2026-12-11 \\
        --slack data/slack/report_channel_2026-12-10_2026-12-11.csv
결과: data/occupancy/shadow_<room>_<start>_<end>/ (커밋 안 함)
"""

import argparse
import json
import sqlite3
from collections import Counter
from datetime import date, datetime, timedelta
from pathlib import Path
from statistics import median

from light import LightStatus
from notify import ReportKind, SlackReport
from presence.alerts import AlertKind
from presence.room_watcher import WatchSettings
from scripts.occupancy_detect import OUT_DIR
from scripts.occupancy_replay import (
    Tick, fake_misses, in_segments, load_reports, load_schedule, nearest_report, replay,
    watched_days, write_csv,
)
from storage import DB_PATH
from stream.camera_info import load_camera_names

LIVE_GAP = timedelta(minutes=2)       # 보고 지연을 잴 때 구간 끝 뒤로 봐주는 시간 (판정 간격 10초 + 여유)
DELAY_LOOKBACK = timedelta(hours=6)   # 보고 지연을 잴 때 이보다 오래전 검출은 같은 이용으로 보지 않는다


def parse_ts(text: str) -> datetime:
    return datetime.strptime(text, "%Y-%m-%d %H:%M:%S")


# ──────────────────────────────────────────────
# DB → Tick
# ──────────────────────────────────────────────
def usable_runs(conn: sqlite3.Connection, room: str) -> list[int]:
    """프레임 유효 시간(max_age)을 판정 간격에 맞춘 뒤의 그림자 실행만."""
    rows = conn.execute("SELECT id, settings FROM runs WHERE room = ? AND mode = 'shadow' ORDER BY id", (room,))
    return [run_id for run_id, settings in rows if "max_age" in json.loads(settings)]


def load_segments(conn: sqlite3.Connection, room: str, runs: list[int], start: date, end: date) -> list[list[Tick]]:
    """실행(run)마다 한 구간. 실행 안에서 기록이 끊겨도 나누지 않는다.

    왜: 실시간 서비스는 PC가 몇 분 멈췄다 돌아와도 프로세스가 그대로라 RoomWatcher 상태를 유지한다.
    예전에는 2분 넘게 끊기면 재시작으로 보고 새 RoomWatcher를 만들어, 운영에서는 나가지 않은
    "감시 시작 점검 → 확인 요망"이 재생에서만 생겼다 (12-15 10:20~10:24 끊김 → 301호 10:34 가짜 알림).
    진짜 재시작은 새 실행 번호가 생기므로 실행 경계만 재시작으로 보면 운영과 같아진다."""
    segments: list[list[Tick]] = []
    lo, hi = f"{start} 00:00:00", f"{end + timedelta(days=1)} 00:00:00"
    for run_id in runs:
        rows = conn.execute(
            "SELECT at, people, missing, light_raw FROM observations"
            " WHERE run_id = ? AND room = ? AND at >= ? AND at < ? ORDER BY at",
            (run_id, room, lo, hi)).fetchall()
        ticks = [Tick(parse_ts(at), people, tuple(json.loads(missing)), LightStatus(light)) for at, people, missing, light in rows]
        if ticks:
            segments.append(ticks)
    return segments


# ──────────────────────────────────────────────
# 실시간에서만 잴 수 있는 시간
# ──────────────────────────────────────────────
def last_seen_before(segments: list[list[Tick]], at: datetime) -> datetime | None:
    """그 시각 전에 사람이 마지막으로 검출된 시각 (같은 구간 안, DELAY_LOOKBACK 이내)."""
    for segment in segments:
        if not segment[0].at <= at <= segment[-1].at + LIVE_GAP:
            continue
        seen = [t.at for t in segment if t.at <= at and t.people > 0 and at - t.at <= DELAY_LOOKBACK]
        return seen[-1] if seen else None
    return None


def report_delays(segments: list[list[Tick]], closures: list[SlackReport]) -> list[dict]:
    """폐쇄 보고마다 마지막 검출 → 보고 게시까지 걸린 분. 보고 인정 범위(지금: 확정 후 3분)를 정할 근거."""
    rows = []
    for r in closures:
        seen = last_seen_before(segments, r.posted_at)
        rows.append({"보고시각": r.posted_at, "마지막검출": seen,
                     "검출→보고(분)": round((r.posted_at - seen).total_seconds() / 60, 1) if seen else None,
                     "본문": r.text})
    return rows


def alert_delays(alerts, kind: AlertKind, key: str) -> list[float]:
    """알림 시각 - details[key] (분). key가 없는 알림(예: 아무도 안 쓴 강의실)은 뺀다."""
    return [round((a.at - a.details[key]).total_seconds() / 60, 2) for a in alerts
            if a.kind is kind and a.details.get(key) is not None]


def within(values: list[float], limit: float) -> str:
    if not values:
        return "-"
    ok = sum(v <= limit for v in values)
    return f"{ok}/{len(values)} = {ok / len(values):.0%} (중앙 {median(values):.1f}분, 최대 {max(values):.1f}분)"


def image_dir_near(conn: sqlite3.Connection, room: str, at: datetime) -> str | None:
    """재생 알림 시각 앞뒤의 그림자 운영 사진 폴더 (사람이 진짜 누락/잘못된 알림을 가를 때 보려고)."""
    lo, hi = at - timedelta(minutes=10), at + timedelta(minutes=1)
    row = conn.execute(
        "SELECT image_dir FROM alerts WHERE room = ? AND image_dir IS NOT NULL AND at BETWEEN ? AND ? ORDER BY at DESC LIMIT 1",
        (room, f"{lo:%Y-%m-%d %H:%M:%S}", f"{hi:%Y-%m-%d %H:%M:%S}")).fetchone()
    return row[0] if row else None


# ──────────────────────────────────────────────
def main() -> None:
    parser = argparse.ArgumentParser(description="그림자 운영 기록 재생 채점 (기능 1·3)")
    parser.add_argument("--room", default="304")
    parser.add_argument("--start", required=True, type=date.fromisoformat)
    parser.add_argument("--end", required=True, type=date.fromisoformat)
    parser.add_argument("--slack", required=True, type=Path, help="게시시각,본문 CSV (Slack 연결로 읽어 온 것)")
    parser.add_argument("--runs", help="쉼표로 구분한 실행 번호 (기본: max_age가 있는 그림자 실행 전부)")
    parser.add_argument("--db", type=Path, default=DB_PATH)
    args = parser.parse_args()

    conn = sqlite3.connect(f"file:{args.db}?mode=ro", uri=True)   # 운영 중인 DB를 읽기만 한다 (WAL이라 쓰기와 안 막힘)
    runs = [int(r) for r in args.runs.split(",")] if args.runs else usable_runs(conn, args.room)
    segments = load_segments(conn, args.room, runs, args.start, args.end)
    if not segments:
        raise SystemExit(f"{args.room}호 {args.start}~{args.end} 실행 {runs}에 기록이 없습니다.")
    schedule = load_schedule(args.room)
    settings = WatchSettings()

    reports = load_reports(args.slack, args.room, args.start, args.end)
    closures = [r for r in reports if r.kind is ReportKind.CLOSED and in_segments(segments, r.posted_at)]
    cameras = load_camera_names(args.room)   # 운영과 같이 5분 넘게 끊긴 카메라는 빼고 판정
    result = replay(segments, args.room, schedule, reports, settings, cameras=cameras)
    misses = fake_misses(segments, args.room, schedule, closures, settings, cameras=cameras)
    delays = report_delays(segments, closures)

    out = OUT_DIR / f"shadow_{args.room}_{args.start}_{args.end}"
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "alerts.csv", [{"시각": a.at, "종류": a.kind.value, "슬랙": "보냄" if a.notify else "기록만", "문장": a.message}
                                   for a in result.alerts])
    checks_rows = []
    for a in result.alerts:
        if a.kind is AlertKind.REPORT_CHECK:
            near, delta = nearest_report(reports, a.at)
            checks_rows.append({"알림시각": a.at, "마지막검출": a.details.get("last_seen"), "가장가까운폐쇄보고": near,
                                "보고-알림(분)": delta, "슬랙": "보냄" if a.notify else "기록만(조교 잠금)",
                                "사진": image_dir_near(conn, args.room, a.at),
                                "판정(사람)": "", "메모": ""})
    write_csv(out / "report_checks.csv", checks_rows)
    write_csv(out / "fake_miss.csv", misses)
    write_csv(out / "report_delay.csv", delays)
    write_csv(out / "usage.csv", [{"시각": a.at, "종류": a.kind.value, "문장": a.message} for a in result.alerts
                                  if a.kind in (AlertKind.USAGE_START, AlertKind.USAGE_ONGOING, AlertKind.USAGE_END)])

    # ── 요약 ──
    ticks = sum(len(s) for s in segments)
    incomplete = sum(1 for s in segments for t in s if t.missing)
    days = watched_days(segments, schedule)
    kinds = Counter(a.kind.value for a in result.alerts)
    n_check = sum(1 for a in result.alerts if a.kind is AlertKind.REPORT_CHECK and a.notify)   # 조교 잠금(기록만)은 뺀다
    n_staff = sum(1 for a in result.alerts if a.kind is AlertKind.REPORT_CHECK and not a.notify)
    matched = [m for m in misses if m["점검있음"]]
    detected = [m for m in matched if m["탐지"]]
    gaps = [d["검출→보고(분)"] for d in delays if d["검출→보고(분)"] is not None]
    lines = [
        f"{args.room}호 그림자 운영 {args.start}~{args.end} · 실행 {runs}",
        f"판정 {ticks}번, 구간 {len(segments)}개, 빠진 카메라가 있는 판정 {incomplete} ({incomplete / ticks:.1%}), 감시 시간 {days:.2f}일치",
        f"폐쇄 보고 {len(closures)}건 (기록이 있는 구간 안), 전체 보고 {len(reports)}건",
        "알림: " + (", ".join(f"{k} {v}" for k, v in sorted(kinds.items())) or "없음"),
        f"슬랙으로 보낼 알림 {sum(a.notify for a in result.alerts)}건, 기록만 {sum(not a.notify for a in result.alerts)}건 (조명 알림 상한)",
        f"'문단속·보고 확인 요망' {n_check}건" + (f" = 주당 {n_check / days * 7:.1f}건" if days else "")
        + f" (진짜 누락 + 잘못된 알림, report_checks.csv에서 사람이 가름) · 조교 잠금으로 기록만 {n_staff}건",
        f"가짜 누락 탐지: {len(detected)}/{len(matched)}" + (f" = {len(detected) / len(matched):.1%}" if matched else "")
        + f" (목표 98%, 분모 50건 이상) · 점검 범위 밖 보고 {len(closures) - len(matched)}건",
        # 목표를 조명으로 나눈다 (12-10 결정): 꺼짐은 확인 요망 7분 안, 켜짐은 "잠깐 자리 비움"을 기다리는 10분 + 여유 1분
        "기능 1 알림 시간, 조명 꺼짐 (마지막 검출 → 확인 요망, 7분 안): "
        + within([m["지연분"] for m in detected if m["지연분"] is not None and m["알림"] == AlertKind.REPORT_CHECK.value], 7),
        "기능 1 알림 시간, 조명 켜짐 (마지막 검출 → 10분째 켜짐, 11분 안): "
        + within([m["지연분"] for m in detected if m["지연분"] is not None and m["알림"] == AlertKind.LIGHT_ON_10MIN.value], 11),
        "기능 3 알림 시간 (첫 검출 → 수업 외 이용 시작, 2분 안): "
        + within(alert_delays(result.alerts, AlertKind.USAGE_START, "first_seen"), 2),
        "보고 지연 (마지막 검출 → 폐쇄 보고): "
        + (f"{len(gaps)}건, 중앙 {median(gaps):.1f}분, 최대 {max(gaps):.1f}분, 지금 범위(약 6분) 안 {sum(g <= 6 for g in gaps)}건"
           if gaps else "-"),
    ]
    (out / "summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"→ {out}")


if __name__ == "__main__":
    main()
