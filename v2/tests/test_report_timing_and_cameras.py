"""
2026-12-10 사용자 결정 세 가지 테스트.

1. 늦은 보고: 인정 범위가 끝난 뒤 온 폐쇄 보고 → 이 점검의 알림을 멈춤 (조명이 켜져 있어도)
2. 보고 후 사람 있음: 폐쇄 보고 3분 뒤에도 사람이 검출되면 감시 시간과 상관없이 바로 알림
3. 카메라 5분 넘게 끊김: 끊김·복구 알림, 남은 카메라로 판정, 알림에 "없이 판정" 표시, 전부 끊기면 판정 중단

실행 (v2 폴더에서):
    uv run python -m pytest tests/test_report_timing_and_cameras.py
"""

from datetime import timedelta

from presence.alerts import AlertKind
from presence.camera_health import CameraHealth
from presence.presence_tracker import Observation
from tests.test_room_watcher import DAY, OFF, ON, Sim, hm, used_until_2000

CAMS = ["CCTV 1", "CCTV 2", "CCTV 3"]


# ── 1. 늦은 보고 ──
def test_late_report_after_check_alert_closes_the_check():
    sim = used_until_2000(reports=["20:20"], until="20:40")   # 범위 19:50~20:06, 확인 요망 20:06, 보고 20:20
    assert sim.of(AlertKind.REPORT_CHECK)[0].at == hm("20:06")
    late = sim.of(AlertKind.REPORT_LATE)
    assert len(late) == 1 and late[0].at == hm("20:20") and "늦은 보고" in late[0].message


def test_late_report_stops_light_repeats_even_when_light_is_on():
    sim = used_until_2000(reports=["20:20"], light_after=ON, until="21:00")
    # 10분째 켜짐 20:10 → 반복 20:15 → 보고 20:20에 멈춤 (20:20 반복은 나가지 않음)
    assert [a.at for a in sim.of(AlertKind.LIGHT_ON_10MIN)] == [hm("20:10")]
    assert [a.at for a in sim.of(AlertKind.LIGHT_REPEAT)] == [hm("20:15")]
    assert len(sim.of(AlertKind.REPORT_LATE)) == 1


def test_late_report_before_any_alert_stops_silently():
    sim = used_until_2000(reports=["20:08"], light_after=ON, until="20:40")   # 범위(~20:06) 뒤, 10분째(20:10) 전
    assert not sim.of(AlertKind.LIGHT_ON_10MIN) and not sim.of(AlertKind.REPORT_LATE)


def test_report_in_window_is_not_late():
    sim = used_until_2000(reports=["20:04"], until="20:40")
    assert not sim.of(AlertKind.REPORT_CHECK) and not sim.of(AlertKind.REPORT_LATE)


# ── 2. 보고 후 사람 있음 ──
def test_people_three_minutes_after_report_alerts_once():
    sim = Sim(reports=["20:00"])
    sim.run("19:50", "20:15", people=2, light=ON)
    found = sim.of(AlertKind.REPORT_BUT_OCCUPIED)
    assert len(found) == 1 and found[0].at == hm("20:03") and "문단속" in found[0].message


def test_leaving_within_three_minutes_of_report_is_normal():
    sim = Sim(reports=["20:00"])
    sim.run("19:50", "20:02", people=2, light=ON)
    sim.run("20:03", "20:20", people=0, light=OFF)
    assert not sim.of(AlertKind.REPORT_BUT_OCCUPIED)


def test_report_during_class_time_still_alerts():
    sim = Sim(reports=["16:30"])   # 감시는 18:05부터. 수업 중에 닫고 보고했는데 사람이 있음
    sim.run("16:00", "16:40", people=5, light=ON)
    assert [a.at for a in sim.of(AlertKind.REPORT_BUT_OCCUPIED)] == [hm("16:33")]


def test_old_report_is_not_linked_to_later_visitors():
    sim = Sim(reports=["20:00"])
    sim.run("19:50", "20:01", people=1)
    sim.run("20:02", "20:30", people=0)
    sim.run("20:31", "20:40", people=1)   # 31분 뒤 새로 온 사람
    assert not sim.of(AlertKind.REPORT_BUT_OCCUPIED)


# ── 3. 카메라 끊김 ──
def test_camera_down_after_five_minutes_then_recovered():
    health = CameraHealth("304", CAMS)
    t0 = DAY.replace(hour=21)
    alerts = []
    for k in range(0, 11):   # 1분 간격, CCTV 2가 21:00~21:10 빠짐
        alerts += health.update(t0 + timedelta(minutes=k), ["CCTV 2"])[2]
    alerts += health.update(t0 + timedelta(minutes=11), [])[2]
    assert [(a.kind, a.at.minute) for a in alerts] == [(AlertKind.CAMERA_DOWN, 5), (AlertKind.CAMERA_UP, 11)]
    assert "끊김 11분" in alerts[1].message


def test_short_outage_has_no_alert_and_stays_missing():
    health = CameraHealth("304", CAMS)
    t0 = DAY.replace(hour=21)
    missing, blind, alerts = health.update(t0, ["CCTV 2"])
    missing, blind, alerts2 = health.update(t0 + timedelta(minutes=4), ["CCTV 2"])
    _, _, alerts3 = health.update(t0 + timedelta(minutes=5), [])
    assert missing == ("CCTV 2",) and blind == () and not (alerts + alerts2 + alerts3)


def test_long_outage_judges_with_remaining_cameras():
    health = CameraHealth("304", CAMS)
    t0 = DAY.replace(hour=21)
    health.update(t0, ["CCTV 2"])
    missing, blind, _ = health.update(t0 + timedelta(minutes=5), ["CCTV 2"])
    assert missing == () and blind == ("CCTV 2",)


def test_all_cameras_down_stops_judging():
    health = CameraHealth("304", CAMS)
    t0 = DAY.replace(hour=21)
    health.update(t0, CAMS)
    missing, blind, alerts = health.update(t0 + timedelta(minutes=5), CAMS)
    assert missing == tuple(CAMS) and blind == ()
    assert [a.kind for a in alerts] == [AlertKind.CAMERA_ALL_DOWN]


def test_exit_is_confirmed_with_blind_camera_and_alert_says_so():
    """CCTV 2가 20:00부터 계속 끊김 → 20:05부터 빼고 판정 → 퇴실 확정 → 확인 요망에 'CCTV 2 없이 판정'."""
    sim = Sim()
    health = CameraHealth("301", CAMS)
    t = hm("19:50")
    while t <= hm("20:30"):
        people = 2 if t < hm("20:00") else 0
        raw_missing = ["CCTV 2"] if t >= hm("20:00") else []
        missing, blind, camera_alerts = health.update(t, raw_missing)
        sim.alerts += camera_alerts + sim.watcher.update(Observation(t, people, missing, blind), OFF)
        t += timedelta(minutes=1)
    check = sim.of(AlertKind.REPORT_CHECK)
    assert len(check) == 1 and "CCTV 2 없이 판정" in check[0].message
    assert check[0].at == hm("20:10")   # 빠짐으로 센 마지막 시각 20:04 → 3분 뒤 20:07 확정 → 범위 끝 20:10
    assert sim.of(AlertKind.CAMERA_DOWN)



# ── 4. 감시 시간 중간에 다시 시작 ──
def test_restart_mid_watch_accepts_reports_since_real_watch_start():
    """21:37 재시작, 강의실은 비어 있음. 20:50 폐쇄 보고가 이미 있었으면 확인 요망을 내지 않는다."""
    sim = Sim(reports=["20:50"])
    sim.run("21:38", "22:00", people=0)
    assert not sim.of(AlertKind.REPORT_CHECK)


def test_restart_mid_watch_without_any_report_still_checks():
    sim = Sim()
    sim.run("21:38", "22:00", people=0)
    check = sim.of(AlertKind.REPORT_CHECK)
    assert len(check) == 1 and "감시 시작 18:05부터" in check[0].message


def test_restart_mid_watch_with_people_reports_real_watch_start():
    sim = Sim()
    sim.run("21:38", "21:45", people=3)
    ongoing = sim.of(AlertKind.USAGE_ONGOING)
    assert len(ongoing) == 1 and "수업 종료 기준 18:05 (시스템 재시작 후 확인)" in ongoing[0].message
