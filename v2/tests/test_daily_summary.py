"""
기능 8 다음 날 이용 요약 테스트.

목표가 "사실과 다른 내용 0건"이라, 요약의 각 줄이 기록과 맞는지를 본다:
- 조명 알림 묶기 (슬랙 n회 + 기록만 m회), 조교 잠금 분리, 이용 구간, 재시작 때 이용은 "시작 모름"
- 기록 없는 구간 (없으면 "이용 없음"이라고 단정하지 않음)
- RoomWatcher가 낸 알림 → SQLite → 다시 읽어 요약 (저장·읽기에서 값이 바뀌지 않는지)

실행 (v2 폴더에서):
    uv run python -m pytest tests/test_daily_summary.py
"""

from datetime import date, datetime, timedelta

from light.light_status import LightStatus
from notify import ReportKind, ReportLog, SlackReport
from presence.alerts import AlertKind
from presence.presence_tracker import Observation
from presence.room_watcher import RoomWatcher, WatchSettings
from scripts.daily_summary import load_alerts, load_record_times
from storage import RecordStore
from summary.daily_summary import AlertRecord, Period, find_gaps, render, render_room, summarize_room

DAY = date(2026, 12, 1)                     # 화요일
PERIOD = Period.of_day(DAY)                 # 12-01 08:30 ~ 12-02 08:30
LATER = datetime(2026, 12, 2, 9, 0)         # 요약을 만든 시각 (기간이 끝난 뒤)


def t(hhmm: str, day: int = 1) -> datetime:
    h, m = map(int, hhmm.split(":"))
    return datetime(2026, 12, day, h, m)


def every_10s(start: datetime, end: datetime) -> list[datetime]:
    out, x = [], start
    while x <= end:
        out.append(x)
        x += timedelta(seconds=10)
    return out


FULL_DAY = every_10s(PERIOD.start, PERIOD.end - timedelta(seconds=10))


def light(at: datetime, kind: AlertKind, no: int, notify: bool, confirmed: datetime) -> AlertRecord:
    return AlertRecord(at, kind, "", {"confirmed_at": confirmed, "light_alert_no": no, "notify": notify})


# ──────────────────────────────────────────────
def test_light_alerts_are_grouped_per_exit_with_slack_and_record_only_counts():
    confirmed = t("17:56")
    alerts = [light(t("18:03"), AlertKind.LIGHT_ON_10MIN, 1, True, confirmed)]
    alerts += [light(t("18:03") + timedelta(minutes=5 * i), AlertKind.LIGHT_REPEAT, i + 1, i < 5, confirmed) for i in range(1, 35)]
    s = summarize_room("301", PERIOD, alerts, FULL_DAY, LATER)
    assert len(s.lights) == 1
    assert (s.lights[0].notified, s.lights[0].recorded_only) == (5, 30)
    text = "\n".join(render_room(s))
    assert "빈 강의실 조명 켜짐 18:03 ~ 20:53 (알림 5회 + 기록만 30회)" in text


def test_old_light_records_without_notify_flag_count_as_sent():
    """12-15 전 기록은 상한이 없었다 → 모두 슬랙 대상으로 센다 (기록과 같게)."""
    alerts = [AlertRecord(t("02:00", 2), AlertKind.LIGHT_ON_10MIN, "", {"confirmed_at": t("01:53", 2)}),
              AlertRecord(t("02:05", 2), AlertKind.LIGHT_REPEAT, "", {"confirmed_at": t("01:53", 2)})]
    s = summarize_room("304", PERIOD, alerts, FULL_DAY, LATER)
    assert "12-02(수) 02:00 ~ 12-02(수) 02:05 (알림 2회)" in "\n".join(render_room(s))


def test_staff_lock_is_listed_apart_from_report_checks():
    alerts = [AlertRecord(t("16:20"), AlertKind.REPORT_CHECK, "", {"last_seen": None, "notify": False}),
              AlertRecord(t("21:40"), AlertKind.REPORT_CHECK, "", {"last_seen": t("21:20")})]
    s = summarize_room("301", PERIOD, alerts, FULL_DAY, LATER)
    assert len(s.report_checks) == 1 and len(s.staff_locks) == 1
    text = "\n".join(render_room(s))
    assert "문단속·보고 확인 요망 21:40 (마지막 검출 21:20)" in text
    assert "조교 잠금으로 봄 (기록만) 16:20" in text


def test_usage_from_end_record_and_open_usage_without_end():
    alerts = [AlertRecord(t("19:00"), AlertKind.USAGE_START, "", {"first_seen": t("18:59")}),
              AlertRecord(t("21:06"), AlertKind.USAGE_END, "",
                          {"start": t("18:59"), "end": t("21:00"), "from_watch_start": False, "reported": True}),
              AlertRecord(t("23:00"), AlertKind.USAGE_START, "", {"first_seen": t("22:59")})]
    text = "\n".join(render_room(summarize_room("301", PERIOD, alerts, FULL_DAY, LATER)))
    assert "수업 외 이용 2회" in text
    assert "18:59 ~ 21:00 (2시간 1분), 폐쇄 보고 있음" in text
    assert "22:59 ~ 이 기간 안에 종료 기록 없음" in text


def test_shadow_does_not_claim_report_missing():
    """그림자 운영은 슬랙을 읽지 않는다 → '폐쇄 보고 없음'이라고 쓰면 사실과 다를 수 있다 (12-10 301호 20:50 보고)."""
    alerts = [AlertRecord(t("20:56"), AlertKind.USAGE_END, "",
                          {"start": t("19:00"), "end": t("20:50"), "from_watch_start": False, "reported": False})]
    s = summarize_room("301", PERIOD, alerts, FULL_DAY, LATER)
    assert "폐쇄 보고 확인 안 함" in "\n".join(render_room(s, shadow=True))
    assert "폐쇄 보고 없음" in "\n".join(render_room(s, shadow=False))


def test_usage_seen_at_restart_has_unknown_start():
    """재시작 때 이미 있던 이용: start는 감시 시작을 거슬러 찾은 값이라 쓰지 않는다 (12-15 304호 '12-14 19:31부터')."""
    new = [AlertRecord(t("19:31"), AlertKind.USAGE_ONGOING, "", {"start": t("19:31") - timedelta(days=1), "restarted": True}),
           AlertRecord(t("21:06"), AlertKind.USAGE_END, "",
                       {"start": t("19:31") - timedelta(days=1), "end": t("21:00"), "from_watch_start": True,
                        "reported": False, "restarted": True})]
    lines = render_room(summarize_room("304", PERIOD, new, FULL_DAY, LATER))
    # 시작을 모르므로 이용 시간(길이)도 쓰지 않는다
    assert "  · 시작 모름 (시스템 재시작 19:31 때 이미 있음) ~ 21:00, 폐쇄 보고 없음" in lines


def test_old_restart_usage_is_found_from_run_start():
    """12-15 전 기록 (restarted 표시 없음): 실행 시작 2분 안의 '이용 중'은 재시작으로 본다 (12-10 301호)."""
    alerts = [AlertRecord(t("19:33"), AlertKind.USAGE_ONGOING, "", {"start": t("19:32")}, run_started=t("19:32")),
              AlertRecord(t("20:44"), AlertKind.USAGE_ONGOING, "", {"start": t("20:44")}, run_started=t("20:43")),
              AlertRecord(t("20:56"), AlertKind.USAGE_END, "", {"start": t("20:44"), "end": t("20:50"), "from_watch_start": True},
                          run_started=t("20:43"))]
    s = summarize_room("301", PERIOD, alerts, FULL_DAY, LATER)
    assert len(s.usages) == 1
    assert s.usages[0].restarted and s.usages[0].start == t("19:33")
    assert "20:44 (수업 종료 때 이미 있음)" not in "\n".join(render_room(s))


def test_normal_watch_start_usage_keeps_its_start():
    alerts = [AlertRecord(t("18:05"), AlertKind.USAGE_ONGOING, "", {"start": t("18:05"), "restarted": False},
                          run_started=t("08:00"))]
    text = "\n".join(render_room(summarize_room("301", PERIOD, alerts, FULL_DAY, LATER)))
    assert "18:05 (수업 종료 때 이미 있음) ~ 이 기간 안에 종료 기록 없음" in text


# ──────────────────────────────────────────────
# 기록 없는 구간
# ──────────────────────────────────────────────
def test_gaps_include_period_edges_and_stop_at_summary_time():
    times = every_10s(t("10:00"), t("12:00")) + every_10s(t("13:00"), t("20:00"))
    gaps = find_gaps(times, PERIOD, until=t("21:00"))
    assert gaps == [(t("08:30"), t("10:00")), (t("12:00"), t("13:00")), (t("20:00"), t("21:00"))]


def test_no_usage_is_not_claimed_over_a_gap():
    times = every_10s(t("15:35"), PERIOD.end - timedelta(seconds=10))
    text = "\n".join(render_room(summarize_room("301", PERIOD, [], times, LATER)))
    assert "수업 외 이용 기록 없음 (아래 기록 없는 구간 제외)" in text
    assert "기록 없는 구간 7시간 5분: 08:30~15:35" in text


def test_room_without_any_record_says_unknown():
    text = "\n".join(render_room(summarize_room("304", PERIOD, [], [], LATER)))
    assert "기록 없음" in text and "알 수 없음" in text and "이용 기록 없음" not in text


def test_header_shows_summary_time_when_period_not_over():
    s = summarize_room("301", PERIOD, [], FULL_DAY[:100], t("20:00"))
    assert "(요약 시각 12-01(화) 20:00까지)" in render([s], t("20:00"), shadow=False)


# ──────────────────────────────────────────────
# 판정 → SQLite → 요약 (저장·읽기에서 값이 바뀌지 않는지)
# ──────────────────────────────────────────────
class EveningTimetable:
    def is_monitoring(self, now: datetime) -> bool:
        return now.hour * 60 + now.minute >= 18 * 60 + 5


def test_watcher_alerts_round_trip_through_sqlite_into_summary():
    store = RecordStore(":memory:")
    run = store.start_run("301", t("17:00"), "live", {}, None)
    log = ReportLog([SlackReport("301", ReportKind.CLOSED, t("20:01"), "301 닫았습니다")])
    watcher = RoomWatcher("301", EveningTimetable(), log, WatchSettings(enter_count=1))
    now = t("17:00")
    while now <= t("21:00"):
        people = 2 if now <= t("20:00") else 0
        light_status = LightStatus.ON if now <= t("20:00") else LightStatus.OFF
        for alert in watcher.update(Observation(now, people, ()), light_status):
            store.add_alert(run, alert, sent=alert.notify)
        store.add_observation(run, "301", now, people, [], "-", "-", "-", True, 0)
        now += timedelta(minutes=1)

    alerts = load_alerts(store.conn, "301", PERIOD)
    times = load_record_times(store.conn, "301", PERIOD)
    s = summarize_room("301", PERIOD, alerts, times, LATER)
    assert len(s.usages) == 1
    u = s.usages[0]
    assert (u.start, u.end, u.reported, u.restarted) == (t("18:05"), t("20:00"), True, False)
    text = "\n".join(render_room(s))
    assert "18:05 (수업 종료 때 이미 있음) ~ 20:00 (1시간 55분), 폐쇄 보고 있음" in text
    assert "문단속·조명 알림 없음" in text
