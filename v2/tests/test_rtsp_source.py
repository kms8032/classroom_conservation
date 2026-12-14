"""
RtspSource 테스트.

진짜 카메라 대신 가짜 CameraManager(FakeManager)를 넣어서,
"CameraManager 결과 → FrameBundle" 변환만 확인한다. 카메라 연결 자체는 check_stream.py로 확인한다.

실행 (v2 폴더에서):
    uv run python -m pytest tests/test_rtsp_source.py
"""

import time
from datetime import datetime

import numpy as np
import pytest

from frames import RtspSource

CAMERAS = ["CCTV 1", "CCTV 2"]


class FakeManager:
    """CameraManager 흉내. 미리 넣어 둔 프레임을 돌려주고, start·stop이 불렸는지 기록한다."""

    def __init__(self, latest: dict):
        self.latest = latest  # {카메라 이름: (이미지, 받은 시각)}
        self.started = False
        self.stopped = False

    def start_all(self):
        self.started = True

    def stop_all(self):
        self.stopped = True

    def get_latest_with_time(self, max_age_sec):
        return self.latest


def image():
    return np.zeros((4, 4, 3), dtype=np.uint8)


def test_받은_카메라는_frames로_빠진_카메라는_missing으로():
    received_at = time.time()
    manager = FakeManager({"CCTV 1": (image(), received_at)})
    source = RtspSource("301", manager=manager, camera_names=CAMERAS)

    bundle = source.read()

    assert set(bundle.frames) == {"CCTV 1"}
    assert bundle.missing == ["CCTV 2"]
    frame = bundle.frames["CCTV 1"]
    assert frame.captured_at == datetime.fromtimestamp(received_at)
    # RTSP 주소에는 비밀번호가 들어 있으므로 출처에는 "rtsp"만 남긴다
    assert frame.source == "rtsp"


def test_카메라가_전부_끊겨도_None이_아니라_전부_missing():
    source = RtspSource("301", manager=FakeManager({}), camera_names=CAMERAS)

    bundle = source.read()

    assert bundle is not None
    assert bundle.frames == {}
    assert bundle.missing == CAMERAS


def test_with_문으로_시작과_정리가_자동으로_됨():
    manager = FakeManager({})

    with RtspSource("301", manager=manager, camera_names=CAMERAS):
        assert manager.started

    assert manager.stopped


def test_manager만_넣고_camera_names를_빼면_오류():
    with pytest.raises(ValueError, match="camera_names"):
        RtspSource("301", manager=FakeManager({}))


# ──────────────────────────────────────────────
# IP 번호 → 10월 번호 (to_logical_cameras, 2026-12-11)
# ──────────────────────────────────────────────
def test_IP_번호를_10월_번호로_바꿈():
    from datetime import date

    from frames import CameraMapping
    from frames.rtsp_source import to_logical_cameras
    from stream.camera_info import CameraInfo

    mapping = CameraMapping({"304": {"periods": [
        {"from": None, "until": "2026-12-08", "folders": {"cam1": "CCTV 1", "cam2": "CCTV 2"}},
        {"from": "2026-12-08", "until": None, "folders": {"cam2": "CCTV 1", "cam1": "CCTV 4"}},
    ]}})
    by_ip = [CameraInfo("304", "CCTV 1", "rtsp://ip1"), CameraInfo("304", "CCTV 2", "rtsp://ip2")]

    after = {cam.name: cam.rtsp_url for cam in to_logical_cameras("304", by_ip, mapping, date(2026, 12, 11))}
    assert after == {"CCTV 1": "rtsp://ip2", "CCTV 4": "rtsp://ip1"}   # 304호 12-08 이후 실제 대응

    before = {cam.name: cam.rtsp_url for cam in to_logical_cameras("304", by_ip, mapping, date(2026, 10, 15))}
    assert before == {"CCTV 1": "rtsp://ip1", "CCTV 2": "rtsp://ip2"}
