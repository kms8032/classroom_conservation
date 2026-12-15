"""
조명 판정 테스트. 실제 강의실 사진 대신, 밝은 픽셀 비율을 정해서 만든 가짜 사진을 쓴다.

실행 (v2 폴더에서):
    uv run python -m pytest tests/test_light.py
"""

from datetime import datetime, timedelta

import numpy as np
import pytest

from frames import Frame, FrameBundle
from light import (
    LightCameraRule, LightConfig, LightReading, LightStatus, LightTracker,
    judge_light, load_light_config, measure,
)
from light.light_config import parse_light_config

T0 = datetime(2026, 12, 1, 14, 0, 0)
CONFIG = LightConfig(
    rules=[
        LightCameraRule(camera="CCTV 4", metric="bright_pct", threshold=13.4),
        LightCameraRule(camera="CCTV 1", metric="bright_pct", threshold=13.4),
    ],
    confirm_count=2,
)


# ──────────────────────────────────────────────
# 가짜 사진
# ──────────────────────────────────────────────
def color_image(white_ratio: float) -> np.ndarray:
    """위쪽 white_ratio 만큼은 흰색(밝은 픽셀), 나머지는 진한 빨강인 컬러 사진 (BGR, 100x100).
    빨강은 채도가 높아서 "적외선(흑백)"으로 잡히지 않는다."""
    img = np.zeros((100, 100, 3), dtype=np.uint8)
    img[:, :] = (0, 0, 150)
    img[: int(100 * white_ratio)] = (255, 255, 255)
    return img


def infrared_image(brightness: int = 230) -> np.ndarray:
    """채도가 0인 회색 사진 = 적외선 모드. 밝아도 꺼짐이어야 한다."""
    return np.full((100, 100, 3), brightness, dtype=np.uint8)


def bundle(images: dict[str, np.ndarray], at: datetime = T0) -> FrameBundle:
    frames = {
        cam: Frame(room="301", camera=cam, captured_at=at, source=f"{cam}.jpg", image=img)
        for cam, img in images.items()
    }
    return FrameBundle(room="301", captured_at=at, frames=frames, missing=[])


def reading(status: LightStatus, minutes: int = 0) -> LightReading:
    return LightReading(room="301", captured_at=T0 + timedelta(minutes=minutes), status=status)


# ──────────────────────────────────────────────
# 지표 계산
# ──────────────────────────────────────────────
def test_밝은_픽셀_비율을_잼():
    metrics = measure(color_image(0.3))
    assert metrics.bright_pct == pytest.approx(30, abs=2)  # 줄이는 과정에서 경계가 조금 섞인다
    assert not metrics.is_infrared


def test_채도가_없으면_적외선():
    assert measure(infrared_image()).is_infrared


def test_제외_영역은_밝기_계산에서_빠짐():
    img = color_image(0.3)  # 위쪽 30%가 흰색
    metrics = measure(img, exclude=[[0, 0, 1, 0.4]])  # 위쪽 40%를 빼면 흰 픽셀이 없다
    assert metrics.bright_pct == pytest.approx(0, abs=1)


def test_알_수_없는_지표_이름은_오류():
    with pytest.raises(ValueError, match="알 수 없는 지표"):
        measure(color_image(0.3)).get("brightnes")


# ──────────────────────────────────────────────
# 한 번의 판정
# ──────────────────────────────────────────────
def test_above_방향_기준값_이상이면_켜짐():
    result = judge_light(bundle({"CCTV 4": color_image(0.3)}), CONFIG)
    assert result.status is LightStatus.ON
    assert result.camera == "CCTV 4"
    assert not result.used_backup


def test_above_방향_기준값_미만이면_꺼짐():
    assert judge_light(bundle({"CCTV 4": color_image(0.05)}), CONFIG).status is LightStatus.OFF


def test_적외선이면_밝아도_꺼짐():
    result = judge_light(bundle({"CCTV 4": infrared_image(250)}), CONFIG)
    assert result.status is LightStatus.OFF
    assert result.infrared
    assert result.margin is None  # 지표를 보지 않고 확정했으므로 "기준값 근처"에 들어가지 않는다


def test_판정용_카메라가_빠지면_예비_카메라로():
    result = judge_light(bundle({"CCTV 1": color_image(0.3)}), CONFIG)
    assert result.status is LightStatus.ON
    assert result.camera == "CCTV 1"
    assert result.used_backup


def test_카메라가_모두_빠지면_알_수_없음():
    assert judge_light(bundle({"CCTV 2": color_image(0.3)}), CONFIG).status is LightStatus.UNKNOWN


def test_차이는_값_빼기_기준값():
    result = judge_light(bundle({"CCTV 4": color_image(0.3)}), CONFIG)
    assert result.margin == pytest.approx(result.value - 13.4, abs=0.01)


# dark_pct는 불을 켜면 작아지는 지표라 "below" 방향으로 쓴다.
# color_image의 빨강(0,0,150)은 밝기 약 45라 어두운 픽셀(60 미만)이다 → dark_pct = (1 - white_ratio) * 100
CONFIG_BELOW = LightConfig(
    rules=[LightCameraRule(camera="CCTV 4", metric="dark_pct", threshold=70.0, on_when="below")],
    confirm_count=2,
)


def test_below_방향_기준값보다_작으면_켜짐():
    result = judge_light(bundle({"CCTV 4": color_image(0.5)}), CONFIG_BELOW)  # dark_pct 50
    assert result.status is LightStatus.ON
    assert result.on_when == "below"


def test_below_방향_기준값보다_크면_꺼짐():
    assert judge_light(bundle({"CCTV 4": color_image(0.1)}), CONFIG_BELOW).status is LightStatus.OFF  # 90


def test_below_방향_기준값과_같으면_켜짐():
    # 채점 스크립트((값-기준값)*방향 >= 0)와 같은 경계 규칙이어야 문서 숫자와 운영 판정이 맞는다
    result = judge_light(bundle({"CCTV 4": color_image(0.3)}), CONFIG_BELOW)  # dark_pct 70
    assert result.value == pytest.approx(70.0)
    assert result.status is LightStatus.ON


def test_below_방향_차이는_켜짐_쪽이_양수():
    on = judge_light(bundle({"CCTV 4": color_image(0.5)}), CONFIG_BELOW)   # 50 → 켜짐 쪽으로 20
    off = judge_light(bundle({"CCTV 4": color_image(0.1)}), CONFIG_BELOW)  # 90 → 꺼짐 쪽으로 20
    assert on.margin == pytest.approx(20.0, abs=0.01)
    assert off.margin == pytest.approx(-20.0, abs=0.01)


def test_below_방향도_적외선이면_꺼짐():
    # 적외선 사진은 회색이라 dark_pct가 0(= 아주 켜짐 쪽)이어도 규칙 1이 먼저다
    result = judge_light(bundle({"CCTV 4": infrared_image(250)}), CONFIG_BELOW)
    assert result.status is LightStatus.OFF
    assert result.margin is None


# ──────────────────────────────────────────────
# 연속 판정
# ──────────────────────────────────────────────
def test_처음에는_알_수_없음():
    assert LightTracker("301").status is LightStatus.UNKNOWN


def test_연속_두_번이면_확정():
    tracker = LightTracker("301", confirm_count=2)
    assert tracker.update(reading(LightStatus.ON, 0)) is None
    change = tracker.update(reading(LightStatus.ON, 1))

    assert tracker.status is LightStatus.ON
    assert change.before is LightStatus.UNKNOWN and change.after is LightStatus.ON
    assert change.changed_at == T0 + timedelta(minutes=1)


def test_한_번_튄_판정은_무시():
    tracker = LightTracker("301", confirm_count=2)
    for minute, status in enumerate([LightStatus.ON, LightStatus.ON, LightStatus.OFF, LightStatus.ON]):
        tracker.update(reading(status, minute))
    assert tracker.status is LightStatus.ON


def test_알_수_없음은_연속을_끊지_않음():
    tracker = LightTracker("301", confirm_count=2)
    tracker.update(reading(LightStatus.ON, 0))
    tracker.update(reading(LightStatus.UNKNOWN, 1))   # 카메라가 잠깐 끊김
    tracker.update(reading(LightStatus.ON, 2))
    assert tracker.status is LightStatus.ON


def test_같은_상태가_계속되면_변화_없음():
    tracker = LightTracker("301", confirm_count=1)
    assert tracker.update(reading(LightStatus.OFF, 0)) is not None
    assert tracker.update(reading(LightStatus.OFF, 1)) is None


# ──────────────────────────────────────────────
# 설정
# ──────────────────────────────────────────────
def test_301호_설정을_읽음():
    config = load_light_config("301")
    # 2026-12-11: 판정용 CCTV 4 → CCTV 1, 예비 CCTV 3 (CCTV 4는 복도 불빛에 꺼짐을 켜짐으로 틀림)
    assert [r.camera for r in config.rules] == ["CCTV 1", "CCTV 3"]
    # 2026-12-09 확정: 두 카메라 모두 dark_pct (작을수록 켜짐)
    assert [r.metric for r in config.rules] == ["dark_pct", "dark_pct"]
    assert [r.on_when for r in config.rules] == ["below", "below"]
    assert config.rules[0].threshold == 31.68


def test_잘못된_설정은_한_번에_알려줌():
    config = {"classrooms": [{"light": {"confirm_count": 0, "cameras": [
        {"name": "CCTV 4", "metric": "밝기", "threshold": 1},
    ]}}]}
    with pytest.raises(ValueError) as error:
        parse_light_config(config)
    assert "알 수 없는 지표" in str(error.value)
    assert "confirm_count" in str(error.value)


def test_on_when을_안_적으면_above():
    config = {"classrooms": [{"light": {"cameras": [
        {"name": "CCTV 4", "metric": "brightness", "threshold": 100},
    ]}}]}
    assert parse_light_config(config).rules[0].on_when == "above"


def test_on_when_오타는_오류():
    # 오타를 기본값(above)으로 넘기면 dark_pct 판정이 통째로 거꾸로 되므로 설정을 읽을 때 막아야 한다
    config = {"classrooms": [{"light": {"cameras": [
        {"name": "CCTV 4", "metric": "dark_pct", "on_when": "bellow", "threshold": 34.93},
    ]}}]}
    with pytest.raises(ValueError, match="on_when"):
        parse_light_config(config)


def test_light_항목이_없으면_오류():
    with pytest.raises(ValueError, match='"light"'):
        parse_light_config({"classrooms": [{}]})


# ──────────────────────────────────────────────
# 적외선 확인 카메라 (infrared_check, 2026-12-11)
# ──────────────────────────────────────────────
CONFIG_IR_CHECK = LightConfig(
    rules=[LightCameraRule(camera="CCTV 1", metric="bright_pct", threshold=13.4)],
    confirm_count=2,
    infrared_check=["CCTV 1", "CCTV 2"],
)


def test_판정용은_컬러라도_확인_카메라가_적외선이면_꺼짐():
    # 304호 12-11 새벽: 판정 카메라가 바깥 불빛으로 컬러·밝게 남아도, 다른 카메라가 적외선이면 불은 꺼진 것
    r = judge_light(bundle({"CCTV 1": color_image(0.5), "CCTV 2": infrared_image()}), CONFIG_IR_CHECK)
    assert r.status is LightStatus.OFF
    assert r.camera == "CCTV 2" and r.infrared and r.used_backup


def test_확인_카메라가_모두_컬러면_판정용_기준값으로():
    r = judge_light(bundle({"CCTV 1": color_image(0.5), "CCTV 2": color_image(0.5)}), CONFIG_IR_CHECK)
    assert r.status is LightStatus.ON
    assert r.camera == "CCTV 1" and r.value is not None


def test_확인_카메라가_빠져도_남은_카메라로():
    r = judge_light(bundle({"CCTV 1": color_image(0.5)}), CONFIG_IR_CHECK)
    assert r.status is LightStatus.ON


def test_infrared_check_설정을_읽음():
    config = load_light_config("304")
    assert config.infrared_check == ["CCTV 1", "CCTV 2"]


def test_infrared_check가_목록이_아니면_오류():
    raw = {"classrooms": [{"light": {"infrared_check": "CCTV 1", "cameras": [
        {"name": "CCTV 1", "metric": "dark_pct", "on_when": "below", "threshold": 30}]}}]}
    with pytest.raises(ValueError, match="infrared_check"):
        parse_light_config(raw)


# ──────────────────────────────────────────────
# 오래 이어진 "알 수 없음" (unknown_after, 2026-12-11)
# ──────────────────────────────────────────────
def test_알_수_없음이_오래_가면_확정도_알_수_없음():
    tracker = LightTracker("304", confirm_count=1, unknown_after=timedelta(minutes=5))
    tracker.update(reading(LightStatus.ON, 0))
    assert tracker.update(reading(LightStatus.UNKNOWN, 1)) is None
    assert tracker.update(reading(LightStatus.UNKNOWN, 5)) is None    # 4분째: 아직 유지
    change = tracker.update(reading(LightStatus.UNKNOWN, 6))          # 5분째
    assert change is not None and change.after is LightStatus.UNKNOWN
    assert tracker.status is LightStatus.UNKNOWN


def test_알_수_없음_뒤에는_처음부터_다시_셈():
    tracker = LightTracker("304", confirm_count=2, unknown_after=timedelta(minutes=5))
    tracker.update(reading(LightStatus.ON, 0))
    tracker.update(reading(LightStatus.ON, 1))
    tracker.update(reading(LightStatus.UNKNOWN, 2))
    tracker.update(reading(LightStatus.UNKNOWN, 8))
    assert tracker.update(reading(LightStatus.ON, 9)) is None          # 한 번으로는 확정 안 함
    assert tracker.update(reading(LightStatus.ON, 10)).after is LightStatus.ON


def test_짧은_끊김은_unknown_after가_있어도_유지():
    tracker = LightTracker("304", confirm_count=1, unknown_after=timedelta(minutes=5))
    tracker.update(reading(LightStatus.ON, 0))
    tracker.update(reading(LightStatus.UNKNOWN, 1))
    tracker.update(reading(LightStatus.ON, 2))
    tracker.update(reading(LightStatus.UNKNOWN, 3))
    tracker.update(reading(LightStatus.UNKNOWN, 7))   # 끊김이 다시 시작된 지 4분
    assert tracker.status is LightStatus.ON
