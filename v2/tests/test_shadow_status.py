"""ops/shadow_status.room_state: 카메라가 전부 끊겼는데 "정상"으로 보이던 문제 (2026-12-11)."""

from datetime import timedelta

from ops.shadow_status import room_state

ALL_304 = ["CCTV 1", "CCTV 2", "CCTV 3", "CCTV 4"]


def test_카메라가_모두_보이면_정상():
    assert room_state(timedelta(seconds=10), [], 4, None) == "정상"


def test_기록은_쌓여도_카메라_전부_끊기면_정상이_아님():
    state = room_state(timedelta(seconds=10), ALL_304, 4, "2026-12-11 06:48:45")
    assert state == "⚠ 카메라 전체 끊김 (06:48부터) → 판정 멈춤"


def test_일부만_빠지면_남은_카메라로_판정_중():
    assert room_state(timedelta(seconds=10), ["CCTV 2"], 4, None) == "△ 카메라 1/4대 빠짐 (CCTV 2)"


def test_기록이_멈춘_것이_가장_먼저():
    # 프로세스가 멈췄으면 마지막 판정의 카메라 상태는 의미가 없다
    assert room_state(timedelta(minutes=7), ALL_304, 4, None) == "⚠ 7분째 기록 없음"


def test_카메라_수를_모르면_전체_끊김은_판단하지_않음():
    assert room_state(timedelta(seconds=10), ALL_304, 0, None).startswith("△ 카메라 4/?대 빠짐")
