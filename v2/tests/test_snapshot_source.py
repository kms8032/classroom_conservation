"""
SnapshotSource 테스트.

pytest가 주는 임시 폴더(tmp_path)에 작은 가짜 사진을 만들어 넣고,
폴더 구조 → 묶음 변환이 규칙대로 되는지 확인한다. 실제 강의실 사진은 쓰지 않는다.

실행 (v2 폴더에서):
    uv run python -m pytest tests/test_snapshot_source.py
"""

from datetime import datetime, time
from pathlib import Path

import cv2
import numpy as np
import pytest

from frames import CameraMapping, CameraMappingError, SnapshotSource
from frames.snapshot_source import default_dir_name, nearest_slot, parse_capture_time

CAMERAS = ["CCTV 1", "CCTV 2"]

# 테스트용 매핑: 기간 구분 없이 camN = CCTV N. 실제 config/cameras.json에 기대지 않게 한다
SIMPLE = CameraMapping({
    "301": {"periods": [{"from": None, "until": None, "folders": {
        "cam1": "CCTV 1", "cam2": "CCTV 2", "cam5": "CCTV 5",
    }}]},
})


def save_image(root: Path, cam_dir: str, date: str, time_text: str, room: str = "301") -> Path:
    """<root>/<room>/<cam_dir>/<date>/<time>.jpg 에 4x4 검은 사진을 만든다."""
    folder = root / room / cam_dir / date
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{time_text}.jpg"
    cv2.imwrite(str(path), np.zeros((4, 4, 3), dtype=np.uint8))
    return path


def make_source(root, camera_ids=CAMERAS, mapping=SIMPLE, **kwargs) -> SnapshotSource:
    return SnapshotSource(root, "301", camera_ids, mapping=mapping, **kwargs)


def bundle_times(source: SnapshotSource) -> list[str]:
    return [b.captured_at.strftime("%H:%M:%S") for b in source]


# ──────────────────────────────────────────────
# 이름 규칙
# ──────────────────────────────────────────────
def test_카메라_이름을_폴더_이름으로_바꿈():
    # collect/가 저장할 때 쓰는 규칙이라 남아 있어야 한다
    assert default_dir_name("CCTV 1") == "cam1"
    assert default_dir_name("CCTV 12") == "cam12"
    with pytest.raises(ValueError):
        default_dir_name("광각")


def test_경로에서_촬영_시각을_읽음():
    assert parse_capture_time("2026-11-20", "14-30-05") == datetime(2026, 11, 20, 14, 30, 5)
    assert parse_capture_time("2026-11-20", "memo") is None


# ──────────────────────────────────────────────
# 묶기 (기본 방식)
# ──────────────────────────────────────────────
def test_같은_시각의_카메라를_한_묶음으로(tmp_path):
    save_image(tmp_path, "cam1", "2026-11-20", "14-30-00")
    save_image(tmp_path, "cam2", "2026-11-20", "14-30-00")

    bundles = list(make_source(tmp_path))

    assert len(bundles) == 1
    bundle = bundles[0]
    assert bundle.captured_at == datetime(2026, 11, 20, 14, 30, 0)
    assert set(bundle.frames) == {"CCTV 1", "CCTV 2"}
    assert bundle.is_complete


def test_묶음은_시각_순서대로_나옴(tmp_path):
    # 일부러 늦은 시각을 먼저 만든다 (파일을 만든 순서와 상관없이 시각 순서로 나와야 함)
    for time_text in ["15-00-00", "14-00-00", "14-30-00"]:
        save_image(tmp_path, "cam1", "2026-11-20", time_text)
        save_image(tmp_path, "cam2", "2026-11-20", time_text)

    assert bundle_times(make_source(tmp_path)) == ["14:00:00", "14:30:00", "15:00:00"]


def test_빠진_카메라는_missing으로_알려줌(tmp_path):
    save_image(tmp_path, "cam1", "2026-11-20", "14-30-00")

    bundle = make_source(tmp_path).read()

    assert set(bundle.frames) == {"CCTV 1"}
    assert bundle.missing == ["CCTV 2"]
    assert not bundle.is_complete


def test_tolerance_기본값은_2분(tmp_path):
    save_image(tmp_path, "cam1", "2026-11-20", "14-30-00")
    save_image(tmp_path, "cam2", "2026-11-20", "14-31-30")

    bundles = list(make_source(tmp_path))

    assert len(bundles) == 1
    # 묶음 시각은 첫 사진 기준, 프레임마다의 시각은 각자 그대로 남는다
    assert bundles[0].captured_at == datetime(2026, 11, 20, 14, 30, 0)
    assert bundles[0].frames["CCTV 2"].captured_at == datetime(2026, 11, 20, 14, 31, 30)


def test_tolerance_경계는_포함(tmp_path):
    save_image(tmp_path, "cam1", "2026-11-20", "14-30-00")
    save_image(tmp_path, "cam2", "2026-11-20", "14-32-00")  # 정확히 120초 차이

    assert len(make_source(tmp_path)) == 1


def test_tolerance를_1초라도_넘으면_다른_묶음(tmp_path):
    save_image(tmp_path, "cam1", "2026-11-20", "14-30-00")
    save_image(tmp_path, "cam2", "2026-11-20", "14-32-01")  # 121초 차이

    bundles = list(make_source(tmp_path))

    # 다른 시각 사진으로 빈 카메라를 채우지 않고, 각 묶음에 빠졌다고 알린다
    assert len(bundles) == 2
    assert bundles[0].missing == ["CCTV 2"]
    assert bundles[1].missing == ["CCTV 1"]


def test_같은_카메라가_tolerance_안에_두_번_나오면_새_묶음(tmp_path):
    # 10초 간격 캡처처럼 한 카메라 사진이 가까이 붙어 있는 경우
    save_image(tmp_path, "cam1", "2026-11-20", "14-30-00")
    save_image(tmp_path, "cam1", "2026-11-20", "14-30-10")

    assert len(make_source(tmp_path, ["CCTV 1"])) == 2


# ──────────────────────────────────────────────
# 묶기 (기준 시각 방식, every_minutes)
# ──────────────────────────────────────────────
def test_가장_가까운_기준_시각():
    assert nearest_slot(datetime(2026, 11, 20, 14, 4), 60) == datetime(2026, 11, 20, 14, 0)
    assert nearest_slot(datetime(2026, 11, 20, 14, 56), 60) == datetime(2026, 11, 20, 15, 0)
    assert nearest_slot(datetime(2026, 11, 20, 14, 30), 60) == datetime(2026, 11, 20, 15, 0)
    # 자정 직전은 다음 날 0시
    assert nearest_slot(datetime(2026, 11, 20, 23, 59), 60) == datetime(2026, 11, 21, 0, 0)


def test_정시만_고르기(tmp_path):
    # 10분 간격 사진 중 정시 ±2분 안의 사진만 남는다
    for time_text in ["13-50-00", "14-00-40", "14-10-00", "14-58-30"]:
        save_image(tmp_path, "cam1", "2026-11-20", time_text)

    source = make_source(tmp_path, ["CCTV 1"], every_minutes=60)
    bundles = list(source)

    # 묶음 시각은 사진 시각이 아니라 기준 시각, 프레임에는 실제 촬영 시각이 남는다
    assert [b.captured_at.strftime("%H:%M") for b in bundles] == ["14:00", "15:00"]
    assert bundles[0].frames["CCTV 1"].captured_at == datetime(2026, 11, 20, 14, 0, 40)


def test_기준_시각마다_카메라별로_가장_가까운_사진(tmp_path):
    # 짧은 간격 캡처: cam1은 정시 근처에 여러 장
    for time_text in ["13-59-00", "14-00-10", "14-01-00"]:
        save_image(tmp_path, "cam1", "2026-11-20", time_text)
    save_image(tmp_path, "cam2", "2026-11-20", "14-01-50")

    bundles = list(make_source(tmp_path, every_minutes=60))

    assert len(bundles) == 1
    assert bundles[0].frames["CCTV 1"].captured_at.strftime("%H:%M:%S") == "14:00:10"
    assert bundles[0].frames["CCTV 2"].captured_at.strftime("%H:%M:%S") == "14:01:50"


def test_기준_시각에서_멀면_missing(tmp_path):
    save_image(tmp_path, "cam1", "2026-11-20", "14-00-00")
    save_image(tmp_path, "cam2", "2026-11-20", "14-05-00")  # 정시에서 5분 → tolerance 2분 밖

    bundle = make_source(tmp_path, every_minutes=60).read()

    assert bundle.missing == ["CCTV 2"]


def test_하루를_나누지_못하는_간격은_오류(tmp_path):
    with pytest.raises(ValueError, match="every_minutes"):
        make_source(tmp_path, every_minutes=7)


# ──────────────────────────────────────────────
# 거르기
# ──────────────────────────────────────────────
def test_start_end_범위만_읽음(tmp_path):
    for date in ["2026-11-19", "2026-11-20", "2026-11-21"]:
        save_image(tmp_path, "cam1", date, "12-00-00")

    source = make_source(
        tmp_path, ["CCTV 1"],
        start=datetime(2026, 11, 20, 0, 0), end=datetime(2026, 11, 20, 23, 59, 59),
    )

    assert len(source) == 1
    assert source.read().captured_at.date().isoformat() == "2026-11-20"


def test_시간대만_읽음(tmp_path):
    for time_text in ["08-59-59", "09-00-00", "12-00-00", "18-00-00", "18-00-01"]:
        save_image(tmp_path, "cam1", "2026-11-20", time_text)

    source = make_source(tmp_path, ["CCTV 1"], time_range=(time(9), time(18)))

    assert bundle_times(source) == ["09:00:00", "12:00:00", "18:00:00"]


def test_자정을_넘는_시간대(tmp_path):
    for time_text in ["21-00-00", "23-00-00", "03-00-00", "07-00-00"]:
        save_image(tmp_path, "cam1", "2026-11-20", time_text)

    source = make_source(tmp_path, ["CCTV 1"], time_range=(time(22), time(6)))

    assert bundle_times(source) == ["03:00:00", "23:00:00"]


def test_맥_숨김파일은_조용히_무시(tmp_path, caplog):
    save_image(tmp_path, "cam1", "2026-11-20", "14-30-00")
    (tmp_path / "301" / "cam1" / "2026-11-20" / "._14-30-00.jpg").write_bytes(b"\x00\x05")

    source = make_source(tmp_path, ["CCTV 1"])

    assert len(source) == 1
    assert "._" not in caplog.text  # 경고로 로그를 채우지 않는다


def test_이름_형식이_다른_파일은_건너뜀(tmp_path):
    save_image(tmp_path, "cam1", "2026-11-20", "14-30-00")
    save_image(tmp_path, "cam1", "2026-11-20", "확인용")

    assert len(make_source(tmp_path, ["CCTV 1"])) == 1


# ──────────────────────────────────────────────
# 카메라 번호 매핑
# ──────────────────────────────────────────────
SWAPPED = CameraMapping({
    "301": {"periods": [
        {"from": None, "until": "2026-11-20", "folders": {"cam1": "CCTV 1", "cam2": "CCTV 2"}},
        {"from": "2026-11-20", "until": None, "folders": {"cam1": "CCTV 2", "cam2": "CCTV 1"}},
    ]},
})


def test_날짜에_따라_같은_폴더가_다른_카메라로(tmp_path):
    before = save_image(tmp_path, "cam1", "2026-11-19", "12-00-00")
    after = save_image(tmp_path, "cam1", "2026-11-20", "12-00-00")

    bundles = list(make_source(tmp_path, mapping=SWAPPED))

    assert bundles[0].frames["CCTV 1"].path == before
    assert bundles[1].frames["CCTV 2"].path == after


def test_camera_ids를_안_주면_매핑의_카메라_전부(tmp_path):
    save_image(tmp_path, "cam1", "2026-11-20", "14-30-00")

    bundle = SnapshotSource(tmp_path, "301", mapping=SIMPLE).read()

    assert bundle.missing == ["CCTV 2", "CCTV 5"]


def test_매핑에_없는_폴더는_건너뜀(tmp_path, caplog):
    save_image(tmp_path, "cam1", "2026-11-20", "14-30-00")
    save_image(tmp_path, "cam9", "2026-11-20", "14-30-00")

    bundles = list(make_source(tmp_path))

    assert len(bundles) == 1
    assert "cam9" in caplog.text


def test_매핑_날짜가_미정이면_멈춤(tmp_path):
    save_image(tmp_path, "cam1", "2026-11-20", "14-30-00")
    undecided = CameraMapping({"301": {"periods": [
        {"from": None, "until": "미정", "folders": {"cam1": "CCTV 1"}},
    ]}})

    with pytest.raises(CameraMappingError, match="정해지지 않았습니다"):
        make_source(tmp_path, ["CCTV 1"], mapping=undecided)


# ──────────────────────────────────────────────
# 예외 상황과 프레임 정보
# ──────────────────────────────────────────────
def test_깨진_사진은_missing으로_처리(tmp_path):
    save_image(tmp_path, "cam1", "2026-11-20", "14-30-00")
    broken = tmp_path / "301" / "cam2" / "2026-11-20" / "14-30-00.jpg"
    broken.parent.mkdir(parents=True)
    broken.write_bytes(b"not an image")

    bundle = make_source(tmp_path).read()

    assert set(bundle.frames) == {"CCTV 1"}
    assert bundle.missing == ["CCTV 2"]


def test_지연_로딩이면_읽을_때까지_파일을_열지_않음(tmp_path):
    broken = tmp_path / "301" / "cam1" / "2026-11-20" / "14-30-00.jpg"
    broken.parent.mkdir(parents=True)
    broken.write_bytes(b"not an image")

    bundle = make_source(tmp_path, ["CCTV 1"], load_images=False).read()

    # 통계용으로는 프레임이 그대로 나오고, 이미지를 실제로 쓸 때에만 오류가 난다
    frame = bundle.frames["CCTV 1"]
    with pytest.raises(OSError):
        frame.image


def test_카메라_폴더가_없어도_멈추지_않음(tmp_path):
    save_image(tmp_path, "cam1", "2026-11-20", "14-30-00")

    bundles = list(make_source(tmp_path, ["CCTV 1", "CCTV 5"]))

    assert len(bundles) == 1
    assert bundles[0].missing == ["CCTV 5"]


def test_강의실_폴더가_없으면_묶음_0개(tmp_path):
    assert len(make_source(tmp_path)) == 0


def test_다_읽으면_None(tmp_path):
    save_image(tmp_path, "cam1", "2026-11-20", "14-30-00")
    source = make_source(tmp_path, ["CCTV 1"])

    assert source.read() is not None
    assert source.read() is None


def test_프레임에_출처와_시각이_붙음(tmp_path):
    path = save_image(tmp_path, "cam1", "2026-11-20", "14-30-00")

    frame = make_source(tmp_path, ["CCTV 1"]).read().frames["CCTV 1"]

    assert frame.room == "301"
    assert frame.camera == "CCTV 1"
    assert frame.captured_at == datetime(2026, 11, 20, 14, 30, 0)
    assert frame.source == "snapshot"
    assert frame.path == path
    assert frame.image.shape == (4, 4, 3)
