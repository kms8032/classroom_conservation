"""
CameraMapping 테스트: 날짜 구간 경계, 설정 오류를 일찍 알리는지.

실행 (v2 폴더에서):
    uv run python -m pytest tests/test_camera_mapping.py
"""

from datetime import date

import pytest

from frames import CameraMapping, CameraMappingError
from frames.camera_mapping import CONFIG_PATH

BEFORE = {"cam1": "CCTV 1", "cam2": "CCTV 2"}
AFTER = {"cam1": "CCTV 2", "cam2": "CCTV 1"}


def mapping(*periods) -> CameraMapping:
    return CameraMapping({"301": {"periods": list(periods)}})


TWO_PERIODS = mapping(
    {"from": None, "until": "2026-11-20", "folders": BEFORE},
    {"from": "2026-11-20", "until": None, "folders": AFTER},
)


def test_until_전날까지는_앞_구간():
    assert TWO_PERIODS.folders_on("301", date(2026, 11, 19)) == BEFORE


def test_until_당일부터는_뒤_구간():
    # until은 포함하지 않으므로, 바뀐 날짜를 until과 from에 똑같이 적으면 빈틈 없이 이어진다
    assert TWO_PERIODS.folders_on("301", date(2026, 11, 20)) == AFTER


def test_카메라_ID_목록은_모든_구간의_합():
    m = mapping(
        {"from": None, "until": "2026-12-01", "folders": {"cam1": "CCTV 1"}},
        {"from": "2026-12-01", "until": None, "folders": {"cam1": "CCTV 1", "cam5": "CCTV 5"}},
    )
    assert m.camera_ids("301") == ["CCTV 1", "CCTV 5"]


def test_구간_밖_날짜는_오류():
    m = mapping({"from": "2026-11-01", "until": None, "folders": BEFORE})
    with pytest.raises(CameraMappingError, match="매핑이"):
        m.folders_on("301", date(2026, 10, 31))


def test_없는_강의실은_오류():
    with pytest.raises(CameraMappingError, match="304호 설정이 없습니다"):
        TWO_PERIODS.camera_ids("304")


def test_날짜가_미정이면_오류():
    m = mapping({"from": None, "until": "미정", "folders": BEFORE})
    with pytest.raises(CameraMappingError, match="정해지지 않았습니다"):
        m.camera_ids("301")


def test_한_강의실이_미정이어도_다른_강의실은_읽힘():
    m = CameraMapping({
        "301": {"periods": [{"from": None, "until": "미정", "folders": BEFORE}]},
        "304": {"periods": [{"from": None, "until": None, "folders": BEFORE}]},
    })
    assert m.camera_ids("304") == ["CCTV 1", "CCTV 2"]


def test_구간이_겹치면_오류():
    m = mapping(
        {"from": None, "until": "2026-11-21", "folders": BEFORE},
        {"from": "2026-11-20", "until": None, "folders": AFTER},
    )
    with pytest.raises(CameraMappingError, match="겹칩니다"):
        m.camera_ids("301")


def test_한_구간에서_두_폴더가_같은_카메라면_오류():
    m = mapping({"from": None, "until": None, "folders": {"cam1": "CCTV 1", "cam2": "CCTV 1"}})
    with pytest.raises(CameraMappingError, match="카메라 ID가 겹칩니다"):
        m.camera_ids("301")


def test_from이_until보다_늦으면_오류():
    m = mapping({"from": "2026-11-20", "until": "2026-11-19", "folders": BEFORE})
    with pytest.raises(CameraMappingError, match="늦습니다"):
        m.camera_ids("301")


def test_실제_설정_파일이_JSON으로_읽힘():
    # 날짜는 미정일 수 있으므로 읽히는지만 본다 (형식 오류로 깨지지 않게)
    CameraMapping.from_file(CONFIG_PATH)
