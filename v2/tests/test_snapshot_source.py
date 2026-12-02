"""
SnapshotSource 테스트.

pytest가 주는 임시 폴더(tmp_path)에 작은 가짜 사진을 만들어 넣고,
폴더 구조 → 묶음 변환이 규칙대로 되는지 확인한다. 실제 강의실 사진은 쓰지 않는다.

실행 (v2 폴더에서):
    uv run python -m pytest tests/test_snapshot_source.py
"""

from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import pytest

from frames import SnapshotSource
from frames.snapshot_source import default_dir_name, parse_capture_time

CAMERAS = ["CCTV 1", "CCTV 2"]


def save_image(root: Path, cam_dir: str, date: str, time: str, room: str = "301") -> Path:
    """<root>/<room>/<cam_dir>/<date>/<time>.jpg 에 4x4 검은 사진을 만든다."""
    folder = root / room / cam_dir / date
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{time}.jpg"
    cv2.imwrite(str(path), np.zeros((4, 4, 3), dtype=np.uint8))
    return path


def read_all(source: SnapshotSource) -> list:
    return list(source)


# ──────────────────────────────────────────────
# 이름 규칙
# ──────────────────────────────────────────────
def test_카메라_이름을_폴더_이름으로_바꿈():
    assert default_dir_name("CCTV 1") == "cam1"
    assert default_dir_name("CCTV 12") == "cam12"


def test_규칙에_안_맞는_카메라_이름은_오류():
    with pytest.raises(ValueError, match="dir_names로 직접 지정"):
        default_dir_name("광각")


def test_경로에서_촬영_시각을_읽음():
    assert parse_capture_time("2026-11-20", "14-30-05") == datetime(2026, 11, 20, 14, 30, 5)
    assert parse_capture_time("2026-11-20", "memo") is None


# ──────────────────────────────────────────────
# 묶기
# ──────────────────────────────────────────────
def test_같은_시각의_카메라를_한_묶음으로(tmp_path):
    save_image(tmp_path, "cam1", "2026-11-20", "14-30-00")
    save_image(tmp_path, "cam2", "2026-11-20", "14-30-00")

    bundles = read_all(SnapshotSource(tmp_path, "301", CAMERAS))

    assert len(bundles) == 1
    bundle = bundles[0]
    assert bundle.captured_at == datetime(2026, 11, 20, 14, 30, 0)
    assert set(bundle.frames) == {"CCTV 1", "CCTV 2"}
    assert bundle.is_complete


def test_묶음은_시각_순서대로_나옴(tmp_path):
    # 일부러 늦은 시각을 먼저 만든다 (파일을 만든 순서와 상관없이 시각 순서로 나와야 함)
    for time in ["15-00-00", "14-00-00", "14-30-00"]:
        save_image(tmp_path, "cam1", "2026-11-20", time)
        save_image(tmp_path, "cam2", "2026-11-20", time)

    times = [b.captured_at.strftime("%H:%M") for b in read_all(SnapshotSource(tmp_path, "301", CAMERAS))]

    assert times == ["14:00", "14:30", "15:00"]


def test_빠진_카메라는_missing으로_알려줌(tmp_path):
    save_image(tmp_path, "cam1", "2026-11-20", "14-30-00")

    bundle = SnapshotSource(tmp_path, "301", CAMERAS).read()

    assert set(bundle.frames) == {"CCTV 1"}
    assert bundle.missing == ["CCTV 2"]
    assert not bundle.is_complete


def test_tolerance_안에서_어긋난_시각은_같은_묶음(tmp_path):
    save_image(tmp_path, "cam1", "2026-11-20", "14-30-00")
    save_image(tmp_path, "cam2", "2026-11-20", "14-30-12")

    bundles = read_all(SnapshotSource(tmp_path, "301", CAMERAS, tolerance_sec=30))

    assert len(bundles) == 1
    # 묶음 시각은 첫 사진 기준, 프레임마다의 시각은 각자 그대로 남는다
    assert bundles[0].captured_at == datetime(2026, 11, 20, 14, 30, 0)
    assert bundles[0].frames["CCTV 2"].captured_at == datetime(2026, 11, 20, 14, 30, 12)


def test_tolerance를_넘으면_다른_묶음(tmp_path):
    save_image(tmp_path, "cam1", "2026-11-20", "14-30-00")
    save_image(tmp_path, "cam2", "2026-11-20", "14-31-00")

    bundles = read_all(SnapshotSource(tmp_path, "301", CAMERAS, tolerance_sec=30))

    assert len(bundles) == 2
    assert bundles[0].missing == ["CCTV 2"]
    assert bundles[1].missing == ["CCTV 1"]


def test_같은_카메라가_tolerance_안에_두_번_나오면_새_묶음(tmp_path):
    # 10초 간격 캡처처럼 한 카메라 사진이 가까이 붙어 있는 경우
    save_image(tmp_path, "cam1", "2026-11-20", "14-30-00")
    save_image(tmp_path, "cam1", "2026-11-20", "14-30-10")

    bundles = read_all(SnapshotSource(tmp_path, "301", ["CCTV 1"], tolerance_sec=30))

    assert len(bundles) == 2


# ──────────────────────────────────────────────
# 거르기·예외 상황
# ──────────────────────────────────────────────
def test_start_end_범위만_읽음(tmp_path):
    for date in ["2026-11-19", "2026-11-20", "2026-11-21"]:
        save_image(tmp_path, "cam1", date, "12-00-00")

    source = SnapshotSource(
        tmp_path, "301", ["CCTV 1"],
        start=datetime(2026, 11, 20, 0, 0), end=datetime(2026, 11, 20, 23, 59, 59),
    )

    assert len(source) == 1
    assert source.read().captured_at.date().isoformat() == "2026-11-20"


def test_이름_형식이_다른_파일은_건너뜀(tmp_path):
    save_image(tmp_path, "cam1", "2026-11-20", "14-30-00")
    save_image(tmp_path, "cam1", "2026-11-20", "확인용")

    assert len(SnapshotSource(tmp_path, "301", ["CCTV 1"])) == 1


def test_깨진_사진은_missing으로_처리(tmp_path):
    save_image(tmp_path, "cam1", "2026-11-20", "14-30-00")
    broken = tmp_path / "301" / "cam2" / "2026-11-20" / "14-30-00.jpg"
    broken.parent.mkdir(parents=True)
    broken.write_bytes(b"not an image")

    bundle = SnapshotSource(tmp_path, "301", CAMERAS).read()

    assert set(bundle.frames) == {"CCTV 1"}
    assert bundle.missing == ["CCTV 2"]


def test_카메라_폴더가_없어도_멈추지_않음(tmp_path):
    save_image(tmp_path, "cam1", "2026-11-20", "14-30-00")

    bundles = read_all(SnapshotSource(tmp_path, "301", ["CCTV 1", "CCTV 5"]))

    assert len(bundles) == 1
    assert bundles[0].missing == ["CCTV 5"]


def test_dir_names로_폴더_이름을_직접_지정(tmp_path):
    save_image(tmp_path, "wide", "2026-11-20", "14-30-00")

    bundle = SnapshotSource(tmp_path, "301", ["광각"], dir_names={"광각": "wide"}).read()

    assert set(bundle.frames) == {"광각"}


def test_다_읽으면_None(tmp_path):
    save_image(tmp_path, "cam1", "2026-11-20", "14-30-00")
    source = SnapshotSource(tmp_path, "301", ["CCTV 1"])

    assert source.read() is not None
    assert source.read() is None


def test_프레임에_출처와_강의실이_붙음(tmp_path):
    path = save_image(tmp_path, "cam1", "2026-11-20", "14-30-00")

    frame = SnapshotSource(tmp_path, "301", ["CCTV 1"]).read().frames["CCTV 1"]

    assert frame.room == "301"
    assert frame.camera == "CCTV 1"
    assert frame.source == str(path)
    assert frame.image.shape == (4, 4, 3)
