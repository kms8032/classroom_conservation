"""
presence/person_count.py 시험.

todo(): 함수가 NotImplementedError면 실패 대신 "건너뜀(skipped)"으로 보이게 한다.
핵심 함수(anchor_point, occupied_seats, count_in_zones)를 뼈대만 두고 작성하던 때 쓴 장치이고,
지금은 모두 작성되어 있어 건너뛰는 테스트가 없어야 한다.
    cd v2 && uv run python -m pytest tests/test_person_count.py -v
"""

import pytest

from detect.person_detector import LEFT_HIP, RIGHT_HIP, Detection
from presence.person_count import (
    CountResult, anchor_point, check_image_size, count_in_seats, count_in_zones, count_people, occupied_seats,
    split_by_conf,
)
from presence.zone_loader import Zones


def todo(func, *args, **kwargs):
    """아직 작성하지 않은 함수면 건너뛴다 (테스트 실패와 '아직 안 씀'을 구분하기 위함)."""
    try:
        return func(*args, **kwargs)
    except NotImplementedError as e:
        pytest.skip(f"아직 작성 안 함: {e}")


# 시험용 좌석: 10x10 정사각형 두 개가 x=10에서 맞닿아 있다. 12번은 두 카메라에 겹쳐 보인다
SQUARE_A = [[0, 0], [10, 0], [10, 10], [0, 10]]
SQUARE_B = [[10, 0], [20, 0], [20, 10], [10, 10]]
SEAT_ROIS = {
    "CCTV 3": {"7": SQUARE_A, "12": SQUARE_B},
    "CCTV 4": {"12": SQUARE_A, "9": SQUARE_B},   # 같은 12번 좌석이 CCTV 4 사진에서는 다른 위치
}
ZONES = {"교탁": [[0, 0], [100, 0], [100, 50], [0, 50]], "복도": [[0, 60], [100, 60], [100, 100], [0, 100]]}


def keypoints_with(left=None, right=None):
    """엉덩이만 정해 주고 나머지 키포인트는 신뢰도 0 (안 보임)."""
    kpts = [(0.0, 0.0, 0.0)] * 17
    if left:
        kpts[LEFT_HIP] = left
    if right:
        kpts[RIGHT_HIP] = right
    return tuple(kpts)


def person(cx, cy, conf=0.9, keypoints=None, half=2):
    """중심이 (cx, cy)인 작은 bbox."""
    return Detection(cx - half, cy - half, cx + half, cy + half, conf, keypoints)


# ──────────────────────────────────────────────
# anchor_point (직접 작성)
# ──────────────────────────────────────────────

def test_기준점_bbox_중심():
    assert todo(anchor_point, Detection(0, 0, 100, 200, 0.9), "bbox_center") == (50, 100)


def test_기준점_엉덩이_둘_다_보이면_가운데():
    det = Detection(0, 0, 100, 200, 0.9, keypoints_with(left=(40, 150, 0.9), right=(60, 170, 0.8)))
    assert todo(anchor_point, det, "hip") == (50, 160)


def test_기준점_엉덩이_하나만_보이면_그_점():
    det = Detection(0, 0, 100, 200, 0.9, keypoints_with(left=(40, 150, 0.9), right=(60, 170, 0.3)))
    assert todo(anchor_point, det, "hip") == (40, 150)


def test_기준점_엉덩이가_안_보이면_bbox_중심():
    det = Detection(0, 0, 100, 200, 0.9, keypoints_with(left=(40, 150, 0.1), right=(60, 170, 0.2)))
    assert todo(anchor_point, det, "hip") == (50, 100)


def test_기준점_키포인트가_없으면_bbox_중심():
    assert todo(anchor_point, Detection(0, 0, 100, 200, 0.9, None), "hip") == (50, 100)


def test_기준점_모르는_방식은_오류():
    with pytest.raises(ValueError):
        todo(anchor_point, Detection(0, 0, 10, 10, 0.9), "head")


# ──────────────────────────────────────────────
# occupied_seats (직접 작성)
# ──────────────────────────────────────────────

def test_좌석_두_카메라에_보이는_12번은_한_번만():
    # CCTV 3의 12번(SQUARE_B)과 CCTV 4의 12번(SQUARE_A)에 같은 사람이 보임
    points = {"CCTV 3": [(15, 5)], "CCTV 4": [(5, 5)]}
    assert todo(occupied_seats, points, SEAT_ROIS) == {"12"}


def test_좌석_한_좌석에_두_점이어도_한_번():
    assert todo(occupied_seats, {"CCTV 3": [(3, 3), (7, 7)]}, SEAT_ROIS) == {"7"}


def test_좌석_밖의_점은_세지_않음():
    assert todo(occupied_seats, {"CCTV 3": [(50, 50)]}, SEAT_ROIS) == set()


def test_좌석_여러_카메라_합집합():
    points = {"CCTV 3": [(5, 5)], "CCTV 4": [(15, 5)]}
    assert todo(occupied_seats, points, SEAT_ROIS) == {"7", "9"}


def test_좌석_경계선_위의_점은_한_좌석만():
    # (10, 5)는 7번(SQUARE_A)과 12번(SQUARE_B)이 맞닿은 선 위 → 한 사람이 두 좌석이 되면 안 된다
    assert len(todo(occupied_seats, {"CCTV 3": [(10, 5)]}, SEAT_ROIS)) == 1


def test_구역_경계선_위의_점은_한_구역만():
    zones = {"A": [[0, 0], [10, 0], [10, 10], [0, 10]], "B": [[10, 0], [20, 0], [20, 10], [10, 10]]}
    assert sum(todo(count_in_zones, [(10, 5)], zones).values()) == 1


def test_좌석_ROI가_없는_카메라는_무시():
    assert todo(occupied_seats, {"CCTV 5": [(5, 5)]}, SEAT_ROIS) == set()


# ──────────────────────────────────────────────
# count_in_seats (2026-12-09: 인원은 좌석 수가 아니라 좌석 ROI 안 사람 수)
# ──────────────────────────────────────────────

def test_사람수_한_좌석에_두_명이면_2명():
    # 11-30 16:30: 24번 ROI에 남녀 두 명 → 좌석은 1개, 사람은 2명
    points = {"CCTV 3": [(3, 3), (7, 7)]}
    assert occupied_seats(points, SEAT_ROIS) == {"7"}
    assert count_in_seats(points, SEAT_ROIS) == 2


def test_사람수_좌석_밖과_ROI_없는_카메라는_세지_않음():
    assert count_in_seats({"CCTV 3": [(5, 5), (50, 50)], "CCTV 5": [(5, 5)]}, SEAT_ROIS) == 1


def test_사람수_경계선_위의_점은_1명():
    assert count_in_seats({"CCTV 3": [(10, 5)]}, SEAT_ROIS) == 1


def test_사람수_겹친_좌석을_두_카메라가_잡아도_1명():
    # 12번에 앉은 한 사람을 CCTV 3·4가 모두 잡음 → 좌석별 최댓값이라 1명 (304호 29번 학생)
    assert count_in_seats({"CCTV 3": [(15, 5)], "CCTV 4": [(5, 5)]}, SEAT_ROIS) == 1


def test_사람수_겹친_좌석에_두_명이면_2명():
    # 한 카메라가 12번에서 두 명, 다른 카메라는 한 명(가려짐) → 많이 본 쪽 2명
    assert count_in_seats({"CCTV 3": [(12, 3), (18, 7)], "CCTV 4": [(5, 5)]}, SEAT_ROIS) == 2


def test_사람수_한쪽_카메라에서만_보이면_그쪽으로_센다():
    # CCTV 3에서 가려지고 CCTV 4에서만 보임 → 1명
    assert count_in_seats({"CCTV 3": [], "CCTV 4": [(5, 5)]}, SEAT_ROIS) == 1


# ──────────────────────────────────────────────
# count_in_zones (직접 작성)
# ──────────────────────────────────────────────

def test_구역별로_센다():
    assert todo(count_in_zones, [(10, 10), (20, 20), (50, 80)], ZONES) == {"교탁": 2, "복도": 1}


def test_구역_밖은_세지_않고_빈_구역은_0():
    assert todo(count_in_zones, [(50, 55)], ZONES) == {"교탁": 0, "복도": 0}


# ──────────────────────────────────────────────
# 묶음 전체 (count_people) — 위 세 함수가 있어야 동작
# ──────────────────────────────────────────────

def test_확정_애매_나누기():
    sure, unsure = split_by_conf([person(0, 0, 0.9), person(0, 0, 0.5), person(0, 0, 0.3)])
    assert [d.conf for d in sure] == [0.9, 0.5]       # 0.5는 확정 (경계 포함)
    assert [d.conf for d in unsure] == [0.3]


def test_인원_좌석과_구역을_더한다():
    detections = {
        "CCTV 3": [person(5, 5), person(15, 5)],        # 7번, 12번
        "CCTV 4": [person(5, 5), person(15, 5, 0.3)],   # 12번(겹침), 9번은 애매라 안 셈
        "CCTV 5": [person(10, 10), person(50, 80)],     # 교탁 1, 복도 1
    }
    zones = {"CCTV 5": Zones((100, 100), ZONES)}
    result = todo(count_people, detections, SEAT_ROIS, zones, missing=["CCTV 1"])  # 7번, 12번(두 카메라가 잡아도 1명)
    assert isinstance(result, CountResult)
    assert result.occupied_seats == {"7", "12"}
    assert result.seat_count == 2
    assert result.seated == 2          # 12번을 두 카메라가 잡아도 좌석별 최댓값이라 1명
    assert result.zone_counts == {"교탁": 1, "복도": 1}
    assert result.total == 4
    assert len(result.ambiguous["CCTV 4"]) == 1
    assert result.missing == ["CCTV 1"] and not result.is_complete


def test_구역_카메라가_빠져도_구역_칸은_0으로_남음():
    zones = {"CCTV 5": Zones((100, 100), ZONES)}
    result = todo(count_people, {"CCTV 3": [person(5, 5)]}, SEAT_ROIS, zones, missing=["CCTV 5"])
    assert result.zone_counts == {"교탁": 0, "복도": 0}
    assert result.total == 1


def test_사진_크기가_ROI와_다르면_오류():
    check_image_size("CCTV 3", (1920, 1080), (1920, 1080))
    with pytest.raises(ValueError):
        check_image_size("CCTV 3", (1280, 720), (1920, 1080))
