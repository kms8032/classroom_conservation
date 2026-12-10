"""
화면 상태(기능 6) 테스트. 실제 사진 대신 화면 영역을 색으로 칠한 가짜 사진을 쓴다.

실행 (v2 폴더에서):
    uv run python -m pytest tests/test_screen.py
"""

from datetime import datetime, timedelta

import numpy as np
import pytest

from frames import Frame, FrameBundle
from screen.features import measure_screen
from screen.screen_config import ScreenRule, load_screen_config, parse_screen_config, shrink
from screen.screen_judge import judge_screen
from screen.screen_status import ScreenStatus
from screen.screen_tracker import ScreenTracker

T0 = datetime(2026, 12, 1, 14, 0, 0)
W, H = 400, 200
# 화면 두 대: A(왼쪽), B(오른쪽). 가짜 사진은 200x400
RAW = {
    "camera": "CCTV 5",
    "image_size": [W, H],
    "inset": 1.0,
    "screens": {"A": [[20, 20], [180, 20], [180, 180], [20, 180]],
                "B": [[220, 20], [380, 20], [380, 180], [220, 180]]},
    "rules": {"on": {"metric": "brightness", "threshold": 80, "on_when": "above"},
              "content": {"metric": "white_pct", "threshold": 50, "on_when": "above"}},
}
CONFIG = parse_screen_config("301", RAW)

OFF = (10, 10, 10)           # 검은 유리
WALLPAPER = (200, 120, 30)   # 진한 파랑(BGR): 밝지만 채도가 높아 "흰 바탕"이 아님
WHITE = (245, 245, 245)      # 판서·문서의 흰 바탕


def picture(a, b) -> np.ndarray:
    img = np.full((H, W, 3), (90, 90, 90), np.uint8)   # 회색 벽 (채도 0이지만 화면 밖이라 판정에 안 들어감)
    img[:, :, 2] = 140                                  # 사진 전체가 흑백(적외선)으로 잡히지 않게 붉은 기를 넣는다
    img[20:181, 20:181] = a
    img[20:181, 220:381] = b
    return img


def bundle(image, at=T0) -> FrameBundle:
    return FrameBundle(room="301", captured_at=at, frames={"CCTV 5": Frame("301", "CCTV 5", at, "snapshot", image=image)}, missing=[])


# ──────────────────────────────────────────────
# 설정
# ──────────────────────────────────────────────
def test_shrink_keeps_center_and_scales():
    square = [[0, 0], [10, 0], [10, 10], [0, 10]]
    assert shrink(square, 0.5) == [[2.5, 2.5], [7.5, 2.5], [7.5, 7.5], [2.5, 7.5]]


def test_rule_boundary_counts_as_match():
    assert ScreenRule("brightness", 80, "above").matches(80)
    assert ScreenRule("dark_pct", 30, "below").matches(30)


def test_bad_direction_raises():
    raw = dict(RAW, rules={"on": {"metric": "brightness", "threshold": 1, "on_when": "up"}})
    with pytest.raises(ValueError):
        parse_screen_config("301", raw)


def test_real_301_config_loads():
    config = load_screen_config("301")
    assert config.camera == "CCTV 5" and set(config.screens) == {"L1", "L2", "R1", "R2"}


# ──────────────────────────────────────────────
# 특징
# ──────────────────────────────────────────────
def test_features_separate_off_wallpaper_white():
    poly = RAW["screens"]["A"]
    off = measure_screen(picture(OFF, OFF), poly)
    wall = measure_screen(picture(WALLPAPER, OFF), poly)
    white = measure_screen(picture(WHITE, OFF), poly)
    assert off.brightness < 20 and off.dark_pct > 99
    assert wall.saturation > 150 and wall.white_pct < 1
    assert white.white_pct > 99 and white.saturation < 5


def test_polygon_outside_image_raises():
    with pytest.raises(ValueError):
        measure_screen(picture(OFF, OFF), [[500, 500], [600, 500], [600, 600]])


# ──────────────────────────────────────────────
# 판정
# ──────────────────────────────────────────────
@pytest.mark.parametrize("a, b, expected, on", [
    (OFF, OFF, ScreenStatus.OFF, ()),
    (WALLPAPER, OFF, ScreenStatus.DESKTOP, ("A",)),          # 한 대만 켜져도 켜짐
    (WALLPAPER, WHITE, ScreenStatus.CONTENT, ("A", "B")),    # 한 대라도 자료면 자료
])
def test_judge_screen(a, b, expected, on):
    reading = judge_screen(bundle(picture(a, b)), CONFIG)
    assert reading.status is expected
    assert reading.on_screens == on
    assert reading.infrared is False


def test_missing_camera_is_unknown():
    empty = FrameBundle(room="301", captured_at=T0, frames={}, missing=["CCTV 5"])
    assert judge_screen(empty, CONFIG).status is ScreenStatus.UNKNOWN


def test_without_content_rule_reports_on_only():
    config = parse_screen_config("301", dict(RAW, rules={"on": RAW["rules"]["on"]}))
    reading = judge_screen(bundle(picture(WHITE, OFF)), config)
    assert reading.status is ScreenStatus.DESKTOP and reading.on_only


def test_without_on_rule_raises():
    config = parse_screen_config("301", dict(RAW, rules={}))
    with pytest.raises(ValueError):
        judge_screen(bundle(picture(OFF, OFF)), config)


def test_wrong_image_size_raises():
    with pytest.raises(ValueError):
        judge_screen(bundle(np.zeros((100, 100, 3), np.uint8)), CONFIG)


def test_label_round_trip():
    assert ScreenStatus.from_label(" content ") is ScreenStatus.CONTENT
    assert ScreenStatus.OFF.is_on is False and ScreenStatus.UNKNOWN.is_on is None
    with pytest.raises(ValueError):
        ScreenStatus.from_label("모름")


# ──────────────────────────────────────────────
# 연속 판정
# ──────────────────────────────────────────────
def test_tracker_needs_two_in_a_row_and_ignores_unknown():
    tracker = ScreenTracker("301", confirm_count=2)
    on = judge_screen(bundle(picture(WALLPAPER, OFF)), CONFIG)
    off = judge_screen(bundle(picture(OFF, OFF), T0 + timedelta(minutes=1)), CONFIG)
    unknown = judge_screen(FrameBundle("301", T0, {}, ["CCTV 5"]), CONFIG)

    assert tracker.update(on) is None                 # 1번째: 아직 확정 안 됨
    assert tracker.update(unknown) is None            # 알 수 없음은 연속을 끊지 않는다
    change = tracker.update(on)
    assert change is not None and change.after is ScreenStatus.DESKTOP
    assert tracker.update(off) is None and tracker.status is ScreenStatus.DESKTOP   # 한 번 꺼짐은 무시
