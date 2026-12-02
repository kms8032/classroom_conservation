"""
좌석 ROI 로더 테스트.

실제 설정 파일(config/classroom_301.json)을 읽는 테스트와,
일부러 잘못 만든 설정(dict)을 넣어 오류를 확인하는 테스트로 나뉜다.

실행 (v2 폴더에서):
    python -m pytest
"""

import cv2
import numpy as np
import pytest

from geometry.roi import is_point_in_polygon
from seat.seat_roi_loader import build_seat_rois, cameras_by_seat, load_seat_rois, to_polygon_order

# config/classroom_301.json → CCTV 3 → seat_lines "7" ("위쪽 선 2점 + 아래쪽 선 2점" 순서)
SEAT_7_RAW = [[1245, 466], [1817, 608], [1059, 735], [1808, 949]]

# config/classroom_301.json → CCTV 1 → seat_lines "23" (원래부터 테두리 순서로 적혀 있음)
SEAT_23_RAW = [[1344, 1001], [1745, 687], [1455, 489], [1095, 633]]


def is_convex(polygon: list[list[int]]) -> bool:
    """선이 교차하지 않는 볼록 다각형이면 True. (⋈ 모양은 볼록하지 않으므로 False)"""
    return cv2.isContourConvex(np.array(polygon, dtype=np.int32))


def make_config(seat_ids: list[str], seat_lines: dict) -> dict:
    """카메라 한 대짜리 설정 dict를 만든다. (잘못된 설정 테스트에서 쓴다)"""
    return {
        "classrooms": [
            {"cameras": [{"name": "CCTV 1", "seat_ids": seat_ids, "seat_lines": seat_lines}]}
        ]
    }


# ──────────────────────────────────────────────
# 점 순서 정리 (to_polygon_order)
# ──────────────────────────────────────────────
def test_JSON_순서는_교차하지만_정리하면_교차하지_않음():
    assert is_convex(SEAT_7_RAW) is False
    assert is_convex(to_polygon_order(SEAT_7_RAW)) is True


def test_정리하면_좌석_안쪽이_모두_안으로_나옴():
    # (1700, 750)은 JSON 순서 그대로면 "밖"으로 나오던 점 (test_roi.py 참고)
    polygon = to_polygon_order(SEAT_7_RAW)
    assert is_point_in_polygon(1482, 690, polygon) is True  # 가운데
    assert is_point_in_polygon(1700, 750, polygon) is True  # 오른쪽 부분
    assert is_point_in_polygon(1500, 400, polygon) is False  # 위쪽 선보다 위


def test_이미_테두리_순서면_같은_점_네_개가_그대로_남음():
    polygon = to_polygon_order(SEAT_23_RAW)
    assert sorted(polygon) == sorted(SEAT_23_RAW)
    assert is_convex(polygon) is True


def test_중복된_점은_하나로_합쳐짐():
    # 301호 CCTV 2의 24번 좌석처럼 같은 점이 두 번 들어 있는 경우 → 삼각형
    polygon = to_polygon_order([[262, 1078], [1505, 1073], [1505, 1073], [923, 637]])
    assert len(polygon) == 3


# ──────────────────────────────────────────────
# 실제 설정 파일 읽기 (load_seat_rois)
# ──────────────────────────────────────────────
def test_301호_카메라_4대():
    seat_rois = load_seat_rois("301")
    assert list(seat_rois) == ["CCTV 1", "CCTV 2", "CCTV 3", "CCTV 4"]


def test_301호_ROI는_31개_좌석은_30석():
    # 12번 좌석이 CCTV 3·4 두 카메라에 겹쳐 보여서 ROI가 하나 더 많다
    seat_rois = load_seat_rois("301")
    roi_count = sum(len(rois) for rois in seat_rois.values())
    assert roi_count == 31
    assert len(cameras_by_seat(seat_rois)) == 30


def test_301호_모든_좌석_ROI가_교차하지_않음():
    # JSON 순서 그대로였다면 31개 중 29개가 교차한다. 로더가 이를 모두 정리했는지 확인
    seat_rois = load_seat_rois("301")
    for camera_name, rois in seat_rois.items():
        for seat_id, polygon in rois.items():
            assert is_convex(polygon), f"{camera_name} {seat_id}번 좌석 ROI가 교차함"


def test_301호_24번_좌석은_삼각형():
    seat_rois = load_seat_rois("301")
    assert len(seat_rois["CCTV 2"]["24"]) == 3


# ──────────────────────────────────────────────
# 좌석 → 카메라 목록 (cameras_by_seat)
# ──────────────────────────────────────────────
def test_12번_좌석은_카메라_두_대가_봄():
    cameras = cameras_by_seat(load_seat_rois("301"))
    assert cameras["12"] == ["CCTV 3", "CCTV 4"]


def test_12번_말고는_모두_카메라_한_대가_봄():
    cameras = cameras_by_seat(load_seat_rois("301"))
    for seat_id, camera_names in cameras.items():
        if seat_id != "12":
            assert len(camera_names) == 1, f"{seat_id}번 좌석: {camera_names}"


# ──────────────────────────────────────────────
# 잘못된 설정 (build_seat_rois)
# ──────────────────────────────────────────────
def test_seat_ids에_있는데_seat_lines가_없으면_오류():
    config = make_config(["7", "8"], {"7": SEAT_7_RAW})
    with pytest.raises(ValueError, match="8번 좌석의 seat_lines가 없습니다"):
        build_seat_rois(config)


def test_seat_lines에_있는데_seat_ids에_없으면_오류():
    config = make_config(["7"], {"7": SEAT_7_RAW, "8": SEAT_7_RAW})
    with pytest.raises(ValueError, match="8번 seat_lines가 seat_ids에 없습니다"):
        build_seat_rois(config)


def test_점이_한_줄_위에만_있으면_오류():
    # 넓이가 없는 ROI에는 어떤 사람도 들어갈 수 없다
    config = make_config(["7"], {"7": [[0, 0], [10, 0], [20, 0], [30, 0]]})
    with pytest.raises(ValueError, match="서로 다른 점이 3개 미만"):
        build_seat_rois(config)


def test_문제가_여러_개면_한_번에_모두_알려줌():
    config = make_config(["7", "8"], {"9": SEAT_7_RAW})
    with pytest.raises(ValueError) as error:
        build_seat_rois(config)
    message = str(error.value)
    assert "7번 좌석의 seat_lines가 없습니다" in message
    assert "8번 좌석의 seat_lines가 없습니다" in message
    assert "9번 seat_lines가 seat_ids에 없습니다" in message


def test_좌석이_없는_카메라는_결과에서_빠짐():
    # 301호 광각 CCTV 5처럼 좌석을 보지 않는 카메라
    config = {"classrooms": [{"cameras": [
        {"name": "CCTV 1", "seat_ids": ["1"], "seat_lines": {"1": [[0, 0], [10, 0], [10, 10], [0, 10]]}},
        {"name": "CCTV 5", "seat_ids": [], "seat_lines": {}},
        {"name": "광각", "camera_id": "x"},
    ]}]}

    assert list(build_seat_rois(config)) == ["CCTV 1"]
