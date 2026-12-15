"""
그림자 운영 기록 재생(shadow_replay) 테스트. 메모리 DB에 판정 기록을 넣고 슬랙 보고를 붙여 다시 돌린다.

실행 (v2 폴더에서):
    uv run python -m pytest tests/test_shadow_replay.py
"""

from datetime import date, datetime, time, timedelta

from notify import ReportKind, SlackReport
from presence.alerts import AlertKind
from scripts.occupancy_replay import replay
from scripts.shadow_replay import alert_delays, load_segments, report_delays, usable_runs
from storage import RecordStore

DAY = datetime(2026, 12, 10)
LEAVE = DAY.replace(hour=21)


class FakeTimetable:
    def is_monitoring(self, now: datetime) -> bool:
        return now.time() >= time(18, 5)


def fill(store: RecordStore, run_id: int, start: datetime, end: datetime, people_at, missing=()):
    t = start
    while t <= end:
        store.add_observation(run_id, "304", t, people_at(t), list(missing), "알 수 없음", "알 수 없음", "-", True, 0)
        t += timedelta(seconds=10)


def make_db():
    store = RecordStore(":memory:")
    old = store.start_run("304", DAY, "shadow", {"interval": 10}, None)                 # run 1: 프레임 유효 시간 2초
    new = store.start_run("304", DAY, "shadow", {"interval": 10, "max_age": 10}, None)
    fill(store, new, DAY.replace(hour=20, minute=50), DAY.replace(hour=21, minute=20), lambda t: 2 if t < LEAVE else 0)
    return store, old, new


def closure(at: datetime) -> SlackReport:
    return SlackReport("304", ReportKind.CLOSED, at, "304 닫았습니다", ())


def test_only_runs_with_frame_age_fix_are_used():
    store, old, new = make_db()
    assert usable_runs(store.conn, "304") == [new]


def test_report_inside_window_suppresses_check_and_missing_report_alerts_within_7_minutes():
    store, _, new = make_db()
    segments = load_segments(store.conn, "304", [new], date(2026, 12, 10), date(2026, 12, 10))
    assert len(segments) == 1 and len(segments[0]) == 181          # 30분 / 10초 + 1

    reported = replay(segments, "304", FakeTimetable(), [closure(LEAVE + timedelta(minutes=4))])
    assert not [a for a in reported.alerts if a.kind is AlertKind.REPORT_CHECK]

    missed = replay(segments, "304", FakeTimetable(), [])
    checks = [a for a in missed.alerts if a.kind is AlertKind.REPORT_CHECK]
    assert len(checks) == 1
    assert checks[0].at - checks[0].details["last_seen"] <= timedelta(minutes=7)


def test_report_delay_is_measured_from_last_detection():
    store, _, new = make_db()
    segments = load_segments(store.conn, "304", [new], date(2026, 12, 10), date(2026, 12, 10))
    rows = report_delays(segments, [closure(LEAVE + timedelta(minutes=12))])
    assert rows[0]["마지막검출"] == LEAVE - timedelta(seconds=10)
    assert rows[0]["검출→보고(분)"] == 12.2


def test_gap_in_a_run_keeps_the_watcher():
    """실행 안에서 끊겨도(PC 멈춤) 운영 프로세스는 그대로이므로 한 구간으로 본다."""
    store, _, new = make_db()
    fill(store, new, DAY.replace(hour=21, minute=30), DAY.replace(hour=21, minute=31), lambda t: 0)   # 10분 끊긴 뒤
    segments = load_segments(store.conn, "304", [new], date(2026, 12, 10), date(2026, 12, 10))
    assert len(segments) == 1


def test_gap_in_a_run_does_not_add_watch_start_check():
    """끊김 뒤에 감시 시작 점검이 다시 돌면 운영에 없던 확인 요망이 생긴다 (12-15 301호 10:34)."""
    store, _, new = make_db()
    fill(store, new, DAY.replace(hour=21, minute=30), DAY.replace(hour=21, minute=50), lambda t: 0)
    segments = load_segments(store.conn, "304", [new], date(2026, 12, 10), date(2026, 12, 10))
    result = replay(segments, "304", FakeTimetable(), [])            # 보고 없음 → 21:00 퇴실에 대한 확인 요망 1건만
    assert len([a for a in result.alerts if a.kind is AlertKind.REPORT_CHECK]) == 1


def test_new_run_is_a_restart():
    store, _, new = make_db()
    again = store.start_run("304", DAY, "shadow", {"interval": 10, "max_age": 10}, None)
    fill(store, again, DAY.replace(hour=21, minute=30), DAY.replace(hour=21, minute=31), lambda t: 0)
    segments = load_segments(store.conn, "304", [new, again], date(2026, 12, 10), date(2026, 12, 10))
    assert len(segments) == 2


def test_usage_start_delay_from_first_detection():
    store = RecordStore(":memory:")
    run = store.start_run("304", DAY, "shadow", {"max_age": 10}, None)
    enter = DAY.replace(hour=22)
    fill(store, run, DAY.replace(hour=21, minute=50), DAY.replace(hour=22, minute=5), lambda t: 1 if t >= enter else 0)
    segments = load_segments(store.conn, "304", [run], date(2026, 12, 10), date(2026, 12, 10))
    alerts = replay(segments, "304", FakeTimetable(), []).alerts
    assert alert_delays(alerts, AlertKind.USAGE_START, "first_seen") == [0.17]   # 연속 2번(10초 뒤) 확인
