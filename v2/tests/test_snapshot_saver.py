"""
SnapshotSaver 테스트: 5분마다 한 번, IP 번호 폴더에, 깨진 화면은 따로 저장하는지.

실행 (v2 폴더에서):
    uv run python -m pytest tests/test_snapshot_saver.py
"""

from datetime import date, datetime, timedelta

import numpy as np
import pytest

from frames import FrameBundle, SnapshotSource
from frames.camera_mapping import CameraMapping
from frames.frame import Frame
from ops.snapshot_saver import SnapshotSaver, looks_broken

# IP 번호와 10월 번호가 서로 엇갈린 상황
MAPPING = CameraMapping({"301": {"periods": [
    {"from": None, "until": None, "folders": {"cam1": "CCTV 2", "cam2": "CCTV 1"}}]}})
NOON = datetime(2026, 12, 14, 12, 0, 0)


def good_image():
    # 100~200 사이만 쓴다: 0~255 무작위면 우연히 깨짐 색(초록)과 같은 픽셀이 섞인다
    return np.random.default_rng(0).integers(100, 200, (320, 320, 3), dtype=np.uint8)


def green_image():
    image = good_image()
    image[200:] = (0, 135, 0)
    return image


def smeared_image():
    image = good_image()
    image[160:] = image[160]   # 한 줄이 아래로 길게 번짐
    return image


def bundle(at, images, missing=(), frame_at=None):
    frames = {cam: Frame("301", cam, frame_at or at, "rtsp", image=img) for cam, img in images.items()}
    return FrameBundle(room="301", captured_at=at, frames=frames, missing=list(missing))


def saver(tmp_path):
    return SnapshotSaver("301", tmp_path, 5, mapping=MAPPING, day=date(2026, 12, 14))


def files(tmp_path):
    return sorted(str(p.relative_to(tmp_path)) for p in tmp_path.rglob("*") if p.is_file())


def both(image=None):
    image = good_image() if image is None else image
    return {"CCTV 1": image, "CCTV 2": image}


def test_10월_번호를_IP_번호_폴더로_되돌려_저장한다(tmp_path):
    saver(tmp_path).step(bundle(NOON + timedelta(seconds=3), {"CCTV 1": good_image()}, ["CCTV 2"]))
    assert files(tmp_path) == ["301/cam2/2026-12-14/12-00-03.jpg"]


def test_저장한_사진을_SnapshotSource가_같은_카메라로_읽는다(tmp_path):
    saver(tmp_path).step(bundle(NOON, both()))
    read = SnapshotSource(tmp_path, "301", mapping=MAPPING).read()
    assert set(read.frames) == {"CCTV 1", "CCTV 2"}
    assert read.frames["CCTV 1"].path.parts[-3] == "cam2"
    assert read.frames["CCTV 1"].image.shape == (320, 320, 3)


def test_5분에_한_번만_저장한다(tmp_path):
    s = saver(tmp_path)
    for sec in range(0, 601, 10):   # 12:00:00 ~ 12:10:00
        s.step(bundle(NOON + timedelta(seconds=sec), both()))
    names = [f.split("/")[-1] for f in files(tmp_path) if "/cam1/" in f]
    assert names == ["12-00-00.jpg", "12-05-00.jpg", "12-10-00.jpg"]


def test_기준_시각에서_1분이_지나_시작하면_다음_시각을_기다린다(tmp_path):
    saver(tmp_path).step(bundle(NOON + timedelta(minutes=2), both()))
    assert files(tmp_path) == []


def test_기준_시각_전에_받은_화면은_쓰지_않는다(tmp_path):
    saver(tmp_path).step(bundle(NOON + timedelta(seconds=2), both(), frame_at=NOON - timedelta(seconds=5)))
    assert files(tmp_path) == []


def test_빠진_카메라는_1분_안에_다시_시도한다(tmp_path):
    s = saver(tmp_path)
    s.step(bundle(NOON, {"CCTV 1": good_image()}, ["CCTV 2"]))
    s.step(bundle(NOON + timedelta(seconds=20), both()))
    assert files(tmp_path) == ["301/cam1/2026-12-14/12-00-20.jpg", "301/cam2/2026-12-14/12-00-00.jpg"]


def test_1분이_지나면_빠진_카메라를_채우지_않는다(tmp_path):
    s = saver(tmp_path)
    s.step(bundle(NOON, {"CCTV 1": good_image()}, ["CCTV 2"]))
    s.step(bundle(NOON + timedelta(seconds=70), both()))
    s.step(bundle(NOON + timedelta(seconds=80), both()))
    assert files(tmp_path) == ["301/cam2/2026-12-14/12-00-00.jpg"]


@pytest.mark.parametrize("broken", [green_image, smeared_image])
def test_끝까지_깨진_화면은_suspect에_저장한다(tmp_path, broken):
    s = saver(tmp_path)
    s.step(bundle(NOON, {"CCTV 1": broken()}))
    s.step(bundle(NOON + timedelta(seconds=70), {"CCTV 1": broken()}))
    assert files(tmp_path) == ["suspect/301/cam2/2026-12-14/12-00-00.jpg"]


def test_깨졌다가_정상이_되면_정상만_저장한다(tmp_path):
    s = saver(tmp_path)
    s.step(bundle(NOON, {"CCTV 1": green_image()}))
    s.step(bundle(NOON + timedelta(seconds=10), {"CCTV 1": good_image()}))
    assert files(tmp_path) == ["301/cam2/2026-12-14/12-00-10.jpg"]


def test_정상_화면은_깨짐으로_보지_않는다():
    assert not looks_broken(good_image())


def test_저장에_실패해도_판정이_멈추지_않는다(tmp_path):
    blocked = tmp_path / "file"
    blocked.write_text("폴더가 아님")
    s = SnapshotSaver("301", blocked, 5, mapping=MAPPING, day=date(2026, 12, 14))
    s.step(bundle(NOON, both()))   # 오류가 올라오지 않아야 한다


def test_하루를_나누지_못하는_간격은_거절한다(tmp_path):
    with pytest.raises(ValueError):
        SnapshotSaver("301", tmp_path, 7, mapping=MAPPING, day=date(2026, 12, 14))
