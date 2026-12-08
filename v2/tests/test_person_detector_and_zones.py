"""
detect/person_detector.py의 결과 변환(to_detections)과 presence/zone_loader.py 시험.
YOLO 모델 없이 돌도록 ultralytics 결과 모양을 흉내 낸 가짜 객체를 쓴다.
"""

import numpy as np
import pytest

from detect.person_detector import LEFT_HIP, to_detections
from presence.zone_loader import build_zones, load_zones


class FakeTensor:
    """ultralytics 결과의 .cpu().numpy() 호출만 흉내 낸다."""

    def __init__(self, array):
        self.array = np.asarray(array, dtype=np.float32)

    def cpu(self):
        return self

    def numpy(self):
        return self.array


class FakeResult:
    def __init__(self, boxes, confs, kxy=None, kconf=None):
        self.boxes = type("Boxes", (), {"xyxy": FakeTensor(boxes), "conf": FakeTensor(confs)})()
        self.keypoints = None if kxy is None else type(
            "Keypoints", (), {"xy": FakeTensor(kxy), "conf": FakeTensor(kconf)})()


def test_검출_변환_키포인트_포함():
    kxy = np.zeros((1, 17, 2))
    kconf = np.zeros((1, 17))
    kxy[0, LEFT_HIP] = [40, 150]
    kconf[0, LEFT_HIP] = 0.9
    [det] = to_detections(FakeResult([[0, 0, 100, 200]], [0.8], kxy, kconf))
    assert (det.x1, det.y1, det.x2, det.y2) == (0, 0, 100, 200)
    assert det.conf == pytest.approx(0.8)
    assert len(det.keypoints) == 17
    assert det.keypoints[LEFT_HIP] == pytest.approx((40, 150, 0.9))


def test_검출_변환_키포인트_없음():
    dets = to_detections(FakeResult([[0, 0, 10, 10], [5, 5, 20, 20]], [0.9, 0.3]))
    assert len(dets) == 2 and dets[0].keypoints is None


def test_검출_없음():
    assert to_detections(FakeResult(np.zeros((0, 4)), np.zeros((0,)))) == []


def test_301호_구역_설정을_읽는다():
    zones = load_zones("301")
    assert zones["CCTV 5"].image_size == (3632, 1632)
    assert set(zones["CCTV 5"].polygons) == {"교탁", "복도"}


def test_구역_파일이_없는_강의실은_빈_dict():
    assert load_zones("999") == {}


def test_점이_3개_미만인_구역은_오류():
    raw = {"CCTV 5": {"image_size": [10, 10], "zones": {"교탁": [[0, 0], [1, 1]]}}}
    with pytest.raises(ValueError, match="교탁"):
        build_zones(raw)
