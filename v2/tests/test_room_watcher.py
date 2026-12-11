"""
RoomWatcher 테스트: 가짜 시간 흐름(1분 간격 관측)으로 기능 1·3의 판정 흐름을 시험한다.

- 판정 표 네 경우 (조명 × 폐쇄 보고)
- 보고 인정 범위 경계 (마지막 검출 10분 전 ~ 확정 후 3분, 양 끝 포함)
- 빠진 카메라, 감시 시작 때 비어 있음/사람 있음, 자정 넘김, 아침 개방

실행 (v2 폴더에서):
    uv run python -m pytest tests/test_room_watcher.py
"""

from datetime import datetime, time, timedelta

import pytest

from light.light_status import LightStatus
from notify import ReportKind, ReportLog, SlackReport
from presence.alerts import AlertKind
from presence.presence_tracker import Observation
from presence.room_watcher import RoomWatcher, WatchSettings

DAY = datetime(2026, 12, 1)        # 화요일. 가짜 시간표: 마지막 수업 17:50 + 정리 15분 → 18:05부터 감시
WATCH_START = time(18, 5)
ON, OFF, UNKNOWN = LightStatus.ON, LightStatus.OFF, LightStatus.UNKNOWN


class FakeTimetable:
    """Timetable.is_monitoring과 같은 모양. 매일 18:05 이후가 감시 시간."""

    def is_monitoring(self, now: datetime) -> bool:
        return now.time() >= WATCH_START


def hm(text: str, day: datetime = DAY) -> datetime:
    h, m = text.split(":")[:2]
    s = text.split(":")[2] if text.count(":") == 2 else "0"
    return day.replace(hour=int(h), minute=int(m), second=int(s))


class Sim:
    """1분마다 관측을 넣고 나온 알림을 모은다."""

    def __init__(self, reports: list[str] = (), settings: WatchSettings = WatchSettings(enter_count=1)):
        log = ReportLog([SlackReport("301", ReportKind.CLOSED, hm(r), "") for r in reports])
        self.watcher = RoomWatcher("301", FakeTimetable(), log, settings)
        self.alerts = []
        self.now: datetime | None = None

    def run(self, start: str, end: str, people: int, light: LightStatus = OFF, missing=(), day: datetime = DAY):
        t, stop = hm(start, day), hm(end, day)
        while t <= stop:
            self.tick(t, people, light, missing)
            t += timedelta(minutes=1)
        return self

    def tick(self, t: datetime, people: int, light: LightStatus = OFF, missing=()):
        self.now = t
        self.alerts += self.watcher.update(Observation(t, people, tuple(missing)), light)

    def kinds(self) -> list[tuple[str, AlertKind]]:
        return [(f"{a.at:%H:%M}", a.kind) for a in self.alerts]

    def of(self, kind: AlertKind):
        return [a for a in self.alerts if a.kind is kind]


def used_until_2000(reports=(), light_after: LightStatus = OFF, until: str = "20:30") -> Sim:
    """수업 때부터 사람이 있다가 20:00에 마지막으로 검출된 강의실. 퇴실 확정 20:03, 보고 인정 범위 19:50~20:06."""
    sim = Sim(reports)
    sim.run("17:50", "20:00", people=3, light=ON)
    sim.run("20:01", until, people=0, light=light_after)
    return sim


# ──────────────────────────────────────────────
# 판정 표 네 경우
# ──────────────────────────────────────────────
def test_light_off_with_report_is_normal_end():
    sim = used_until_2000(reports=["20:01"])
    assert sim.kinds() == [("18:05", AlertKind.USAGE_ONGOING), ("20:06", AlertKind.USAGE_END)]
    assert sim.of(AlertKind.USAGE_END)[0].message == "301호 이용 종료 20:00, 1시간 55분, 폐쇄 보고 있음"


def test_light_off_without_report_asks_to_check_after_window():
    sim = used_until_2000()
    assert ("20:05", AlertKind.REPORT_CHECK) not in sim.kinds()   # 범위가 끝나기 전에는 기다린다
    assert sim.of(AlertKind.REPORT_CHECK)[0].at == hm("20:06")    # 마지막 검출 후 6분 (목표 7분 안)
    assert len(sim.of(AlertKind.REPORT_CHECK)) == 1               # 한 번만
    assert "폐쇄 보고 없음" in sim.of(AlertKind.USAGE_END)[0].message


def test_light_on_without_report_waits_ten_minutes_then_repeats():
    sim = used_until_2000(light_after=ON, until="20:24")
    light = [(t, k) for t, k in sim.kinds() if k in (AlertKind.LIGHT_ON_10MIN, AlertKind.LIGHT_REPEAT)]
    # 마지막 검출 20:00부터 10분 → 20:10 (12-10 결정: 확정 20:03 기준이던 20:13에서 바뀜)
    assert light == [("20:10", AlertKind.LIGHT_ON_10MIN), ("20:15", AlertKind.LIGHT_REPEAT), ("20:20", AlertKind.LIGHT_REPEAT)]
    assert not sim.of(AlertKind.REPORT_CHECK)    # 켜짐 + 보고 없음은 "잠깐 자리 비움" → 조명 알림으로만


def test_light_on_with_report_alerts_immediately():
    sim = used_until_2000(reports=["19:58"], light_after=ON, until="20:09")
    light = [(t, k) for t, k in sim.kinds() if k in (AlertKind.LIGHT_ON, AlertKind.LIGHT_REPEAT)]
    assert light == [("20:03", AlertKind.LIGHT_ON), ("20:08", AlertKind.LIGHT_REPEAT)]


# ──────────────────────────────────────────────
# 보고 인정 범위
# ──────────────────────────────────────────────
@pytest.mark.parametrize("report, accepted", [
    ("19:50:00", True),    # 마지막 검출 10분 전 (시작, 포함)
    ("19:49:59", False),   # 그보다 오래됨 → 인정 안 함
    ("20:06:00", True),    # 확정 후 3분 (끝, 포함)
    ("20:06:01", False),   # 범위가 끝난 뒤 → 이미 알림
])
def test_report_window_bounds(report, accepted):
    sim = used_until_2000(reports=[report])
    assert bool(sim.of(AlertKind.REPORT_CHECK)) is not accepted


def test_future_report_is_not_seen_early():
    """재생 시험에서 미래 보고를 미리 보지 않는다: 20:05 보고는 20:05 판정부터 보인다."""
    sim = used_until_2000(reports=["20:05"], light_after=ON, until="20:06")
    assert sim.of(AlertKind.LIGHT_ON)[0].at == hm("20:05")


def test_light_unknown_still_checks_report():
    sim = used_until_2000(light_after=UNKNOWN)
    assert sim.of(AlertKind.REPORT_CHECK)[0].at == hm("20:06")
    assert not sim.of(AlertKind.LIGHT_ON_10MIN)


# ──────────────────────────────────────────────
# 사람이 다시 들어옴, 빠진 카메라
# ──────────────────────────────────────────────
def test_reentry_stops_light_repeat_and_starts_new_usage():
    sim = used_until_2000(reports=["19:58"], light_after=ON, until="20:04")
    sim.run("20:05", "20:05", people=1, light=ON)
    sim.run("20:06", "20:15", people=1, light=ON)
    kinds = sim.kinds()
    assert ("20:05", AlertKind.USAGE_END) in kinds         # 범위 중간이라도 앞 이용을 닫는다
    assert ("20:05", AlertKind.USAGE_START) in kinds
    assert not sim.of(AlertKind.LIGHT_REPEAT)               # 사람이 들어왔으니 반복 멈춤


def test_missing_camera_delays_exit_check():
    sim = Sim()
    sim.run("17:50", "20:00", people=3)
    sim.run("20:01", "20:02", people=0, missing=("CCTV 3",))   # 못 봤을 수 있다
    sim.run("20:03", "20:20", people=0)
    # 마지막으로 빠진 20:02부터 3분 → 20:05 확정 → 범위 끝 20:08
    assert sim.of(AlertKind.REPORT_CHECK)[0].at == hm("20:08")
    assert "마지막 검출 20:00" in sim.of(AlertKind.REPORT_CHECK)[0].message


# ──────────────────────────────────────────────
# 감시 시작, 이용 시작·종료 문장
# ──────────────────────────────────────────────
def test_no_alerts_outside_watch_time():
    sim = Sim()
    sim.run("15:00", "15:30", people=2)
    sim.run("15:31", "18:04", people=0, light=ON)
    assert sim.alerts == []


def test_watch_start_occupied_reports_ongoing_usage():
    sim = Sim()
    sim.run("17:00", "18:10", people=2)
    assert sim.kinds() == [("18:05", AlertKind.USAGE_ONGOING)]
    assert sim.alerts[0].message == "301호 이용 중, 수업 종료 기준 18:05"


@pytest.mark.parametrize("reports, expect_alert", [([], True), (["18:07"], False), (["18:03"], True)])
def test_watch_start_empty_room_checks_report_from_watch_start(reports, expect_alert):
    """수업 후 아무도 안 쓴 강의실: 감시 시작 ~ 시작 후 3분의 보고만 인정 (기능정의서 그대로).
    18:03 보고는 범위 밖이라 알림이 나간다 — 정리하며 일찍 보고한 경우의 잘못된 알림 후보 (branch_notes)."""
    sim = Sim(reports)
    sim.run("17:00", "17:50", people=2)
    sim.run("17:51", "18:20", people=0)
    assert bool(sim.of(AlertKind.REPORT_CHECK)) is expect_alert
    if expect_alert:
        assert sim.of(AlertKind.REPORT_CHECK)[0].at == hm("18:08")


def test_usage_start_and_end_messages():
    sim = Sim(reports=["18:06"], settings=WatchSettings(enter_count=2))
    sim.run("17:51", "21:09", people=0)
    sim.run("21:10", "23:40", people=2)
    sim.run("23:41", "23:50", people=0)
    assert sim.of(AlertKind.USAGE_START)[0].message == "301호 수업 외 이용 시작 21:10"   # 연속 검출의 첫 시각
    assert sim.of(AlertKind.USAGE_START)[0].at == hm("21:11")                        # 확정은 두 번째 검출
    assert sim.of(AlertKind.USAGE_END)[0].message == "301호 이용 종료 23:40, 2시간 30분, 폐쇄 보고 없음"
    assert sim.of(AlertKind.REPORT_CHECK)[0].at == hm("23:46")


# ──────────────────────────────────────────────
# 자정·아침
# ──────────────────────────────────────────────
def test_overnight_use_is_checked_after_midnight():
    """다음 날이 수업 있는 날이어도 아침 개방(08:30) 전에는 감시한다."""
    sim = Sim()
    sim.run("22:00", "23:59", people=1)
    nxt = DAY + timedelta(days=1)
    sim.run("00:00", "00:30", people=1, day=nxt)
    sim.run("00:31", "00:45", people=0, day=nxt)
    check = sim.of(AlertKind.REPORT_CHECK)
    assert check and check[0].at == hm("00:36", nxt)


def test_watch_ends_at_morning_open_without_alerts():
    sim = Sim()
    nxt = DAY + timedelta(days=1)
    sim.run("08:00", "08:20", people=1, day=nxt)
    sim.run("08:21", "08:29", people=0, light=ON, day=nxt)      # 08:24 확정, 아직 10분 안 됨
    before = len(sim.alerts)
    sim.run("08:30", "09:30", people=0, light=ON, day=nxt)      # 개방 뒤에는 감시 밖
    assert len(sim.alerts) == before
