"""
재생 시험 스크립트의 판정 부분 테스트 (사진·YOLO 없이 가짜 Tick으로).

실행 (v2 폴더에서):
    uv run python -m pytest tests/test_occupancy_replay.py
"""

from datetime import datetime, time, timedelta

from light import LightStatus
from notify import ReportKind, SlackReport
from presence.alerts import AlertKind
from scripts.occupancy_replay import Tick, fake_misses, replay, split_segments
from presence.room_watcher import WatchSettings

DAY = datetime(2026, 12, 1)
OFF = LightStatus.OFF


class FakeTimetable:
    def is_monitoring(self, now: datetime) -> bool:
        return now.time() >= time(18, 5)


def ticks(start: str, end: str, people: int, step: int = 10) -> list[Tick]:
    h, m = map(int, start.split(":"))
    t = DAY.replace(hour=h, minute=m)
    h, m = map(int, end.split(":"))
    stop = DAY.replace(hour=h, minute=m)
    out = []
    while t <= stop:
        out.append(Tick(t, people, (), OFF))
        t += timedelta(minutes=step)
    return out


def closed(hhmm: str) -> SlackReport:
    h, m = map(int, hhmm.split(":"))
    return SlackReport("301", ReportKind.CLOSED, DAY.replace(hour=h, minute=m), f"301호 문 닫았습니다 {hhmm}")


def test_split_segments_on_long_gaps():
    a = ticks("10:00", "10:30", 0)
    b = ticks("12:00", "12:20", 0)            # 1시간 반 끊김 → 새 구간
    segments = split_segments(b + a)           # 순서가 섞여 들어와도 시각 순으로
    assert [len(s) for s in segments] == [4, 3]


def test_replay_with_report_has_no_check_alert_and_without_report_alerts():
    """10분 스냅샷: 21:00 마지막 검출 → 21:10 퇴실 확정 → 범위 20:50~21:13 → 21:20 묶음에서 확인 요망."""
    segs = split_segments(ticks("17:00", "21:00", 2) + ticks("21:10", "22:00", 0))
    settings = WatchSettings(enter_count=1)
    with_report = replay(segs, "301", FakeTimetable(), [closed("21:05")], settings)
    assert not [a for a in with_report.alerts if a.kind is AlertKind.REPORT_CHECK]
    without = replay(segs, "301", FakeTimetable(), [], settings)
    [check] = [a for a in without.alerts if a.kind is AlertKind.REPORT_CHECK]
    assert check.at == DAY.replace(hour=21, minute=20)


def test_fake_miss_counts_only_reports_inside_a_check_window():
    segs = split_segments(ticks("17:00", "21:00", 2) + ticks("21:10", "22:00", 0))
    rows = fake_misses(segs, "301", FakeTimetable(), [closed("21:05"), closed("21:40")], WatchSettings(enter_count=1))
    inside, outside = rows
    assert inside["점검있음"] and inside["탐지"] and inside["지연분"] == 20.0   # 21:00 → 21:20
    assert not outside["점검있음"] and outside["탐지"] is None                 # 범위(~21:13) 밖 보고는 분모에서 뺀다
