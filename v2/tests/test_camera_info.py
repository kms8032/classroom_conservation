"""
카메라 설정 읽기 테스트. 실제 비밀번호 대신 가짜 .env 값을 넣어 주소가 규칙대로 만들어지는지만 본다.

실행 (v2 폴더에서):
    uv run python -m pytest tests/test_camera_info.py
"""

import pytest

from stream import camera_info
from stream.camera_info import build_rtsp_url, load_camera_names, load_cameras

FAKE_ENV = {
    "CAM_ID": "admin",
    "CAM_PASSWORD": "p@ss#1",
    "CAM_PORT": "554",
    **{f"CAM_301_IP{i}": f"10.0.0.{i}" for i in range(1, 6)},
}


def test_301호_카메라_이름에_광각_CCTV_5가_있음():
    assert load_camera_names("301") == ["CCTV 1", "CCTV 2", "CCTV 3", "CCTV 4", "CCTV 5"]


def test_제조사별로_주소_경로가_다름(monkeypatch):
    for key, value in FAKE_ENV.items():
        monkeypatch.setenv(key, value)

    assert build_rtsp_url("10.0.0.1", "tplink").endswith("@10.0.0.1:554/stream1")
    assert build_rtsp_url("10.0.0.5", "hikvision").endswith("@10.0.0.5:554/Streaming/Channels/201")


def test_IP에_포트를_붙이면_그_포트로_접속함(monkeypatch):
    for key, value in FAKE_ENV.items():
        monkeypatch.setenv(key, value)

    # 중계 PC를 거칠 때: 카메라마다 다른 포트, 공통 CAM_PORT(554)는 무시
    assert build_rtsp_url("10.30.23.22:8554", "tplink").endswith("@10.30.23.22:8554/stream1")
    assert build_rtsp_url("10.30.23.22:8558", "hikvision").endswith(
        "@10.30.23.22:8558/Streaming/Channels/201"
    )


def test_비밀번호_특수문자는_인코딩됨(monkeypatch):
    for key, value in FAKE_ENV.items():
        monkeypatch.setenv(key, value)

    # @ 와 # 가 그대로 들어가면 주소가 깨지므로 %40, %23 으로 바뀌어야 한다
    assert build_rtsp_url("10.0.0.1", "tplink").startswith("rtsp://admin:p%40ss%231@")


def test_CCTV_5는_hikvision_주소로_만들어짐(monkeypatch):
    for key, value in FAKE_ENV.items():
        monkeypatch.setenv(key, value)
    # 실제 .env 파일을 읽지 않게 막는다 (가짜 값만 쓰기 위함)
    monkeypatch.setattr(camera_info, "load_env", lambda: None)

    cameras = {cam.name: cam for cam in load_cameras("301")}

    assert cameras["CCTV 5"].rtsp_url.endswith("@10.0.0.5:554/Streaming/Channels/201")
    assert cameras["CCTV 1"].rtsp_url.endswith("@10.0.0.1:554/stream1")


def test_CAM_301_IP5가_없으면_빠진_키를_알려줌(monkeypatch):
    for key, value in FAKE_ENV.items():
        monkeypatch.setenv(key, value)
    monkeypatch.delenv("CAM_301_IP5")
    monkeypatch.setattr(camera_info, "load_env", lambda: None)

    with pytest.raises(KeyError, match="CAM_301_IP5"):
        load_cameras("301")


def test_camera_id는_없어도_됨(monkeypatch):
    # camera_id는 장비 기록용이라 JSON에 없어도 에러가 나지 않아야 한다 (CCTV 5는 비워 둠)
    for key, value in FAKE_ENV.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setattr(camera_info, "load_env", lambda: None)

    cameras = {cam.name: cam for cam in load_cameras("301")}

    assert cameras["CCTV 1"].camera_id == "CMQHMSGP4"
    assert cameras["CCTV 5"].camera_id is None


def test_모든_IP에_포트가_있으면_CAM_PORT_없어도_됨(monkeypatch):
    for key, value in FAKE_ENV.items():
        monkeypatch.setenv(key, value)
    monkeypatch.delenv("CAM_PORT")
    for i in range(1, 6):
        monkeypatch.setenv(f"CAM_301_IP{i}", f"10.30.23.22:{8553 + i}")
    monkeypatch.setattr(camera_info, "load_env", lambda: None)

    urls = [cam.rtsp_url for cam in load_cameras("301")]
    assert urls[0].endswith("@10.30.23.22:8554/stream1")
    assert urls[4].endswith("@10.30.23.22:8558/Streaming/Channels/201")


def test_포트_없는_IP가_있는데_CAM_PORT도_없으면_에러(monkeypatch):
    for key, value in FAKE_ENV.items():
        monkeypatch.setenv(key, value)
    monkeypatch.delenv("CAM_PORT")
    monkeypatch.setattr(camera_info, "load_env", lambda: None)

    with pytest.raises(KeyError, match="CAM_PORT"):
        load_cameras("301")