"""
재생 시험 2단계: 검출 캐시(occupancy_detect.py) + 날짜가 있는 슬랙 보고로 RoomWatcher(기능 1·3)를 돌려 채점한다.

무엇을 재나 (기능정의서 기능 1 ⑥, 기능 3 ⑥)
1. 알림 목록: 실제 보고로 재생했을 때 나온 알림 전부 → alerts.csv
   "문단속·보고 확인 요망"은 진짜 누락이거나 잘못된 알림이다. 자동으로는 못 가르므로 가장 가까운 보고 시각을 붙여
   사람이 확인할 수 있게 한다 (report_checks.csv). 주당 건수도 낸다 (목표: 잘못된 알림 주 1회 이하).
2. 가짜 누락 탐지율 (목표 98%): 실제 폐쇄 보고를 하나씩 지우고 다시 재생 → 그 보고를 받아 줬던 점검에서
   "확인 요망" 또는 "조명 10분째 켜짐"이 나가면 탐지. 분모 = 실제 재생에서 어떤 점검이 받아 준 보고 (fake_miss.csv)
   - 어떤 점검의 인정 범위에도 들지 않은 보고는 따로 센다: 시스템이 퇴실을 다른 시각에 봤다는 뜻이라
     지워도 "그 보고에 대한 탐지"를 정의할 수 없다 (그리고 원래 재생에서 이미 잘못된 알림 후보가 된다).
3. 수업 외 이용 기록 (기능 3 현황): 이용 시작·종료 → usage.csv

재생 방식
- 묶음 간격이 GAP(30분)보다 길게 끊긴 곳(사진이 없는 날 등)은 "시스템이 꺼졌다 켜짐"으로 보고 RoomWatcher를 새로 만든다.
- 조명은 묶음마다 판정(캐시)한 값을 LightTracker(연속 2번)에 넣은 확정 상태를 쓴다 (운영과 같은 흐름).
- 보고는 RoomWatcher가 "지금"까지만 본다 (미래 보고를 미리 보지 않음).

카메라 모드 (--cameras)
- full: 캐시의 빠진 카메라를 그대로 쓴다. 301호는 11-30~12-04만 5대가 다 있어 그 전 날짜는 퇴실을 확정하지 못한다.
- wide-only: 광각(CCTV 5)만 쓴다. 301호 10·11월(광각만 있음)을 재생하기 위한 모드. 운영과 다른 조건이므로 결과를 따로 보고한다.

사람 세기 (--presence)
- any: conf 이상인 검출이 어느 카메라에든 하나라도 있으면 사람 있음 (기능 1·3은 "강의실에 사람이 있나"를 묻는다)
- roi: 재실 인원(count_people)과 같이 좌석 ROI·교탁·복도 구역 안만 센다. 좌석 ROI 사이 틈에 선 사람은 놓친다

한계 (보고서에 그대로 적는다)
- 10분 간격 스냅샷이라 "마지막 검출 후 7분 안 알림", "입실 후 2분 안 알림"은 잴 수 없다 → 짧은 간격 캡처·운영에서 잰다.
- 마지막 검출 시각이 실제 퇴실보다 최대 10분 이를 수 있다 (다음 사진에서야 비어 있음을 본다).

실행 (v2 폴더에서, feat/finetune-target의 presence/timetable.py와 config/timetable_<room>.json이 필요):
    uv run python -m scripts.occupancy_replay --room 301 --start 2026-10-22 --end 2026-12-04 --cameras wide-only --presence any
결과: data/occupancy/replay_<room>_<cameras>_<presence>/ (커밋 안 함)
"""

import argparse
import csv
import pickle
from collections import Counter
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path
from statistics import median

from light import LightReading, LightStatus, LightTracker
from notify import ReportKind, ReportLog, RoomLists, SlackReport, classify_message
from presence.alerts import Alert, AlertKind
from presence.person_count import count_people
from presence.camera_health import CameraHealth
from presence.presence_tracker import Observation, people_present
from presence.room_watcher import ExitCheck, RoomWatcher, WatchSettings
from presence.watch_window import Schedule, is_watching
from presence.zone_loader import load_zones
from scripts.occupancy_detect import OUT_DIR, cache_path
from scripts.person_count_eval import CHOSEN, room_cameras
from seat.seat_roi_loader import load_seat_image_sizes, load_seat_rois

V2 = Path(__file__).resolve().parent.parent
SLACK_CSV = V2 / "data" / "slack" / "report_channel_2026-10-22_2026-12-04.csv"
GAP = timedelta(minutes=30)          # 이보다 길게 사진이 끊기면 "시스템 재시작"으로 본다
MISS_ALERTS = (AlertKind.REPORT_CHECK, AlertKind.LIGHT_ON_10MIN)   # 미보고를 알리는 알림 (기능 1 ⑥ "알림 발송")


@dataclass(frozen=True)
class Tick:
    """재생 한 걸음 = 묶음 하나."""

    at: datetime
    people: int
    missing: tuple[str, ...]
    light: LightStatus   # 그 묶음 하나의 조명 판정 (연속 판정 전)


# ──────────────────────────────────────────────
# 캐시 → Tick
# ──────────────────────────────────────────────
class PeopleCounter:
    """캐시의 검출 → 사람 수. 카메라 모드와 세는 방식을 여기서만 다룬다."""

    def __init__(self, room: str, cameras: str, presence: str, conf: float):
        self.room, self.presence, self.conf = room, presence, conf
        seat_cameras, self.wide = room_cameras(room)
        if cameras == "wide-only":
            if not self.wide:
                raise SystemExit(f"{room}호에는 광각 카메라가 없어 wide-only를 쓸 수 없습니다")
            self.used = {self.wide}
        else:
            self.used = set(seat_cameras) | ({self.wide} if self.wide else set())
        if presence == "roi":
            self.seat_rois = {c: r for c, r in load_seat_rois(room).items() if c in self.used}
            self.zones = {c: z for c, z in load_zones(room).items() if c in self.used}
            self.seat_sizes = load_seat_image_sizes(room)

    def tick(self, at: datetime, entry: dict) -> Tick:
        detections = {c: d for c, d in entry["detections"].items() if c in self.used}
        missing = tuple(c for c in entry["missing"] if c in self.used)
        if self.presence == "any":
            people = people_present(detections, self.conf)   # 운영(run_shadow)과 같은 함수
        else:
            _, _, _, anchor = CHOSEN
            people = count_people(detections, self.seat_rois, self.zones, image_sizes=entry["sizes"],
                                  missing=list(missing), anchor=anchor, conf_sure=self.conf,
                                  seat_image_sizes=self.seat_sizes).total
        return Tick(at, people, missing, entry["light"].status)


def split_segments(ticks: list[Tick], gap: timedelta = GAP) -> list[list[Tick]]:
    """시각 순 Tick을 끊긴 곳마다 나눈다."""
    segments: list[list[Tick]] = []
    for t in sorted(ticks, key=lambda t: t.at):
        if not segments or t.at - segments[-1][-1].at > gap:
            segments.append([])
        segments[-1].append(t)
    return segments


# ──────────────────────────────────────────────
# 재생
# ──────────────────────────────────────────────
@dataclass
class ReplayResult:
    alerts: list[Alert]
    checks: list[ExitCheck]


def replay(segments: list[list[Tick]], room: str, schedule: Schedule, reports: list[SlackReport],
           settings: WatchSettings = WatchSettings(), light_confirm: int = 2,
           cameras: list[str] | None = None) -> ReplayResult:
    """cameras를 주면 운영과 같이 5분 넘게 끊긴 카메라를 빼고 판정한다 (그림자 운영 재생용).
    10분 스냅샷 재생은 주지 않는다: 한 번 빠지면 바로 10분이라 '오래 끊김'과 구분이 안 된다."""
    log = ReportLog(reports)
    alerts: list[Alert] = []
    checks: list[ExitCheck] = []
    for segment in segments:
        watcher = RoomWatcher(room, schedule, log, settings)   # 끊긴 뒤에는 재시작처럼 "알 수 없음"부터
        light = LightTracker(room, confirm_count=light_confirm)
        health = CameraHealth(room, cameras) if cameras else None
        for t in segment:
            light.update(LightReading(room=room, captured_at=t.at, status=t.light))
            missing, blind = t.missing, ()
            if health is not None:
                missing, blind, camera_alerts = health.update(t.at, t.missing)
                alerts += camera_alerts
            alerts += watcher.update(Observation(t.at, t.people, missing, blind), light.status)
        checks += watcher.checks
    return ReplayResult(alerts, checks)


def covering_check(checks: list[ExitCheck], at: datetime) -> ExitCheck | None:
    """그 시각을 보고 인정 범위에 넣는 점검.

    여러 개면 실제 퇴실(마지막 검출이 있는 점검)을 먼저, 그중 가장 늦게 만든 것.
    감시 시작·재시작 점검(마지막 검출 없음)은 범위가 감시 시작부터라 넓어서, 실제 퇴실 점검이 있으면 그쪽이 맞다
    (12-10: 재시작 점검 16:05~21:41이 20:50 보고를 가로채 지연을 못 잼).
    """
    found = [c for c in checks if c.window_start <= at <= c.window_end]
    exits = [c for c in found if c.last_seen is not None]
    return (exits or found)[-1] if found else None


def fake_misses(segments, room, schedule, closures: list[SlackReport], settings: WatchSettings,
                cameras: list[str] | None = None) -> list[dict]:
    """폐쇄 보고를 하나씩 지우고 재생 → 그 보고를 받아 줬던 점검이 미보고 알림을 냈나."""
    base = replay(segments, room, schedule, closures, settings, cameras=cameras)
    rows = []
    for report in closures:
        matched = covering_check(base.checks, report.posted_at)
        row = {"보고시각": report.posted_at, "본문": report.text, "점검있음": matched is not None,
               "마지막검출": matched.last_seen if matched else None, "탐지": None, "알림": "", "알림시각": None, "지연분": None}
        if matched is not None:
            others = [r for r in closures if r is not report]
            removed = replay(segments, room, schedule, others, settings, cameras=cameras)
            check = covering_check(removed.checks, report.posted_at)
            hit = [a for a in removed.alerts
                   if a.kind in MISS_ALERTS and a.notify   # 기록만 한 알림(조교 잠금)은 관리자에게 안 가므로 탐지가 아니다
                   and check is not None and a.details.get("window") == (check.window_start, check.window_end)]
            row["탐지"] = bool(hit)
            if hit:
                row["알림"], row["알림시각"] = hit[0].kind.value, hit[0].at
                if check.last_seen:
                    row["지연분"] = round((hit[0].at - check.last_seen).total_seconds() / 60, 1)
        rows.append(row)
    return rows


# ──────────────────────────────────────────────
# 입력 읽기
# ──────────────────────────────────────────────
def load_reports(path: Path, room: str, start: date, end: date) -> list[SlackReport]:
    rooms = RoomLists.load()
    reports = []
    with open(path, encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            posted = datetime.fromisoformat(row["게시시각"])
            if not start <= posted.date() <= end + timedelta(days=1):   # 다음 날 새벽 보고까지
                continue
            reports += [r for r in classify_message(row["본문"], posted, rooms) if r.room == room]
    return reports


def load_schedule(room: str) -> Schedule:
    try:
        from presence.timetable import load_timetable   # feat/finetune-target 브랜치에 있다
    except ImportError:
        raise SystemExit("presence/timetable.py가 없습니다. feat/finetune-target을 main에 merge한 뒤 실행하세요.")
    return load_timetable(room)


def in_segments(segments: list[list[Tick]], at: datetime) -> bool:
    return any(s[0].at <= at <= s[-1].at for s in segments)


def watched_days(segments, schedule: Schedule) -> float:
    """감시 시간에 사진이 있었던 날 수 (묶음 간격 × 감시 중 묶음 수). 주당 알림 수의 분모."""
    minutes = 0.0
    for segment in segments:
        for a, b in zip(segment, segment[1:]):
            if is_watching(schedule, a.at):
                minutes += (b.at - a.at).total_seconds() / 60
    return minutes / (60 * 24)


# ──────────────────────────────────────────────
def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def nearest_report(reports: list[SlackReport], at: datetime) -> tuple[datetime | None, float | None]:
    closures = [r.posted_at for r in reports if r.kind is ReportKind.CLOSED]
    if not closures:
        return None, None
    best = min(closures, key=lambda t: abs(t - at))
    return best, round((best - at).total_seconds() / 60, 1)


def main() -> None:
    parser = argparse.ArgumentParser(description="기능 1·3 재생 시험")
    parser.add_argument("--room", default="301")
    parser.add_argument("--start", required=True, type=date.fromisoformat)
    parser.add_argument("--end", required=True, type=date.fromisoformat)
    parser.add_argument("--cameras", choices=["full", "wide-only"], default="full")
    parser.add_argument("--presence", choices=["any", "roi"], default="any")
    parser.add_argument("--conf", type=float, default=0.5, help="사람으로 볼 검출 신뢰도 (CLAUDE.md·재실 인원 확정 기준 0.5)")
    parser.add_argument("--slack", type=Path, default=SLACK_CSV)
    parser.add_argument("--cache-start", type=date.fromisoformat, help="캐시 파일 이름의 시작일 (기본 --start)")
    parser.add_argument("--cache-end", type=date.fromisoformat, help="캐시 파일 이름의 끝일 (기본 --end)")
    args = parser.parse_args()

    path = cache_path(args.room, args.cache_start or args.start, args.cache_end or args.end)
    if not path.exists():
        raise SystemExit(f"검출 캐시가 없습니다: {path}\n먼저 scripts/occupancy_detect.py를 돌리세요.")
    items = pickle.loads(path.read_bytes())["items"]
    counter = PeopleCounter(args.room, args.cameras, args.presence, args.conf)
    ticks = [counter.tick(at, e) for at, e in items.items() if args.start <= at.date() <= args.end]
    segments = split_segments(ticks)
    schedule = load_schedule(args.room)
    settings = WatchSettings()

    reports = load_reports(args.slack, args.room, args.start, args.end)
    closures = [r for r in reports if r.kind is ReportKind.CLOSED and in_segments(segments, r.posted_at)]
    result = replay(segments, args.room, schedule, reports, settings)
    misses = fake_misses(segments, args.room, schedule, closures, settings)

    out = OUT_DIR / f"replay_{args.room}_{args.cameras}_{args.presence}"
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "alerts.csv", [{"시각": a.at, "종류": a.kind.value, "슬랙": "보냄" if a.notify else "기록만", "문장": a.message}
                                   for a in result.alerts])
    checks_rows = []
    for a in result.alerts:
        if a.kind is AlertKind.REPORT_CHECK:
            near, delta = nearest_report(reports, a.at)
            checks_rows.append({"알림시각": a.at, "마지막검출": a.details.get("last_seen"), "가장가까운폐쇄보고": near,
                                "보고-알림(분)": delta, "슬랙": "보냄" if a.notify else "기록만(조교 잠금)",
                                "판정(사람)": "", "메모": ""})
    write_csv(out / "report_checks.csv", checks_rows)
    write_csv(out / "fake_miss.csv", misses)
    write_csv(out / "usage.csv", [{"시각": a.at, "종류": a.kind.value, "문장": a.message} for a in result.alerts
                                  if a.kind in (AlertKind.USAGE_START, AlertKind.USAGE_ONGOING, AlertKind.USAGE_END)])

    # ── 요약 ──
    days = watched_days(segments, schedule)
    kinds = Counter(a.kind.value for a in result.alerts)
    n_check = sum(1 for a in result.alerts if a.kind is AlertKind.REPORT_CHECK and a.notify)   # 조교 잠금(기록만)은 뺀다
    matched = [m for m in misses if m["점검있음"]]
    detected = [m for m in matched if m["탐지"]]
    delays = [m["지연분"] for m in detected if m["지연분"] is not None]
    lines = [
        f"{args.room}호 {args.start}~{args.end} · 카메라 {args.cameras} · 사람 세기 {args.presence} (conf {args.conf})",
        f"묶음 {len(ticks)}개, 끊김으로 나눈 구간 {len(segments)}개, 감시 시간 사진 {days:.1f}일치",
        f"폐쇄 보고 {len(closures)}건 (사진이 있는 구간 안), 전체 보고 {len(reports)}건",
        "알림: " + ", ".join(f"{k} {v}" for k, v in sorted(kinds.items())),
        f"'문단속·보고 확인 요망'(슬랙) {n_check}건 = 주당 "
        f"{n_check / days * 7:.1f}건 (진짜 누락 + 잘못된 알림, report_checks.csv에서 사람이 가름)" if days else "감시 시간 사진 없음",
        f"가짜 누락 탐지: {len(detected)}/{len(matched)}"
        + (f" = {len(detected) / len(matched):.1%}" if matched else "")
        + f" (목표 98%, 분모 = 점검이 받아 준 보고) · 점검 범위 밖 보고 {len(closures) - len(matched)}건",
        f"탐지 지연(마지막 검출 → 알림, 10분 스냅샷 기준 참고값): 중앙 {median(delays):.0f}분, 최대 {max(delays):.0f}분" if delays else "탐지 지연: -",
        "한계: 10분 간격 스냅샷이라 '7분 안 알림'·'입실 후 2분 안 알림'은 측정 불가 (짧은 간격 캡처에서 잼)",
    ]
    (out / "summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"→ {out}")


if __name__ == "__main__":
    main()
