"""
재실 추적기 테스트: 연속 검출 → 입실, 3분 미검출 → 퇴실, 빠진 카메라는 퇴실 확정을 막음.

실행 (v2 폴더에서):
    uv run python -m pytest tests/test_presence_tracker.py
"""

from datetime import datetime, timedelta

from presence.presence_tracker import Entered, Exited, Observation, Occupancy, PresenceTracker

T0 = datetime(2026, 12, 1, 20, 0)


def at(minutes: float) -> datetime:
    return T0 + timedelta(minutes=minutes)


def obs(minutes: float, people: int, missing: tuple[str, ...] = ()) -> Observation:
    return Observation(at(minutes), people, missing)


def test_enter_needs_consecutive_detections():
    t = PresenceTracker(enter_count=2)
    assert t.update(obs(0, 0)) is None
    assert t.update(obs(1, 1)) is None            # 한 번은 오검출일 수 있다
    assert t.update(obs(2, 0)) is None            # 끊기면 처음부터
    assert t.update(obs(3, 2)) is None
    event = t.update(obs(4, 2))
    assert event == Entered(first_seen=at(3), confirmed_at=at(4))
    assert t.status is Occupancy.OCCUPIED


def test_exit_after_three_minutes_without_detection():
    t = PresenceTracker(enter_count=1)
    t.update(obs(0, 1))
    assert t.update(obs(1, 0)) is None
    assert t.update(obs(2.9, 0)) is None
    assert t.update(obs(3, 0)) == Exited(last_seen=at(0), confirmed_at=at(3))   # 정확히 3분이면 확정
    assert t.status is Occupancy.EMPTY


def test_ten_minute_snapshots_confirm_exit_on_next_empty_bundle():
    """스냅샷 간격(10분)이 3분보다 길면 다음 빈 묶음에서 바로 확정된다."""
    t = PresenceTracker(enter_count=1)
    t.update(obs(0, 3))
    assert t.update(obs(10, 0)) == Exited(last_seen=at(0), confirmed_at=at(10))


def test_missing_camera_blocks_exit_and_restarts_the_count():
    t = PresenceTracker(enter_count=1)
    t.update(obs(0, 1))
    assert t.update(obs(2, 0, missing=("CCTV 3",))) is None   # 못 봤을 수 있다
    assert t.update(obs(3, 0)) is None                         # 마지막 검출 3분이지만 2분에 카메라가 빠졌다
    assert t.update(obs(4.9, 0)) is None
    event = t.update(obs(5, 0))                                 # 빠졌던 시각(2분)부터 3분
    assert event == Exited(last_seen=at(0), confirmed_at=at(5))   # 이용 종료 시각은 여전히 마지막 검출


def test_missing_camera_with_person_counts_as_seen():
    """기능 3: 카메라가 빠져도 남은 카메라에서 사람이 잡히면 검출로 인정."""
    t = PresenceTracker(enter_count=2)
    t.update(obs(0, 1, missing=("CCTV 5",)))
    assert isinstance(t.update(obs(1, 1, missing=("CCTV 5",))), Entered)


def test_unknown_becomes_empty_after_three_minutes_from_first_observation():
    t = PresenceTracker()
    assert t.update(obs(0, 0)) is None
    assert t.status is Occupancy.UNKNOWN          # 재시작 직후에는 추측하지 않는다
    assert t.update(obs(3, 0)) == Exited(last_seen=None, confirmed_at=at(3))
    assert t.status is Occupancy.EMPTY
