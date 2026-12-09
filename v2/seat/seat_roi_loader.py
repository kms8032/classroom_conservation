"""
강의실 설정 JSON에서 좌석 ROI(다각형)를 읽어 카메라별로 묶는다.

결과 모양:

    {"CCTV 3": {"7": [[x, y], ...], "12": [[x, y], ...]},
     "CCTV 4": {"12": [[x, y], ...], ...}, ...}

왜 카메라 이름으로 묶나?
- CameraManager.get_latest_frames()가 프레임을 카메라 이름("CCTV 1")으로 돌려준다.
- 프레임 하나를 판단할 때는 그 카메라에 보이는 좌석만 확인하면 되므로, 같은 이름으로 바로 찾을 수 있게 한다.

왜 점 순서를 바꾸나?
- JSON의 seat_lines는 v1에서 "위쪽 선 2점 + 아래쪽 선 2점" 순서로 적은 것이라,
  그대로 이으면 선이 교차하는 나비넥타이(⋈) 모양이 된다 (301호 31개 중 29개).
- geometry/roi.py의 is_point_in_polygon은 받은 순서를 그대로 믿으므로, 여기서 테두리 순서로 정리해서 넘긴다.
"""

import json
from pathlib import Path

import cv2
import numpy as np

# 이 파일 위치(v2/seat/)를 기준으로 경로를 잡는다 (stream/camera_info.py와 같은 방식).
# 어느 폴더에서 실행하든 같은 파일을 찾게 하기 위함이다.
V2_DIR = Path(__file__).resolve().parent.parent
CONFIG_DIR = V2_DIR / "config"


def load_seat_rois(room: str) -> dict[str, dict[str, list[list[int]]]]:
    """config/classroom_<room>.json 을 읽어 카메라별 좌석 다각형을 만든다.

    다각형은 테두리 순서로 정리된 상태라 is_point_in_polygon에 바로 넣을 수 있다.
    설정에 문제가 있으면 ValueError를 낸다.
    """
    config_path = CONFIG_DIR / f"classroom_{room}.json"
    with open(config_path, encoding="utf-8") as f:
        config = json.load(f)
    return build_seat_rois(config)


def load_seat_image_sizes(room: str) -> dict[str, tuple[int, int]]:
    """카메라별 좌석 ROI를 그린 사진 크기 (classroom_<room>.json의 image_size).

    왜 카메라마다 적나: 301호는 1920x1080, 304호는 2688x1520처럼 강의실·카메라마다 다르다.
    ROI 좌표는 그린 사진의 픽셀 기준이라, 다른 크기의 사진에 쓰면 엉뚱한 곳을 가리킨다.
    image_size가 없는 카메라는 결과에서 빠진다 (크기 확인을 하지 않음).
    """
    with open(CONFIG_DIR / f"classroom_{room}.json", encoding="utf-8") as f:
        config = json.load(f)
    return {cam["name"]: tuple(cam["image_size"]) for cam in config["classrooms"][0]["cameras"] if cam.get("image_size")}


def build_seat_rois(config: dict) -> dict[str, dict[str, list[list[int]]]]:
    """JSON에서 읽은 dict → 카메라별 좌석 다각형.

    파일 읽기(load_seat_rois)와 나눈 이유: 테스트에서 일부러 잘못된 설정을 dict로 만들어
    넣어 볼 수 있게 하기 위함이다 (잘못된 JSON 파일을 따로 만들 필요가 없음).
    """
    # 설정 파일 하나에는 강의실 하나만 들어 있다 (camera_info.load_cameras와 같은 가정)
    camera_configs = config["classrooms"][0]["cameras"]

    # 문제를 하나 찾을 때마다 멈추면 고치고 다시 실행하기를 여러 번 반복해야 하므로,
    # 모두 모아서 한 번에 알려준다 (camera_info._check_env_keys와 같은 방식)
    problems = []
    seat_rois = {}

    for cam in camera_configs:
        name = cam["name"]
        # 좌석을 보지 않는 카메라(301호 광각 CCTV 5: 교탁·복도·강의실 전체용)는 seat_ids가 없거나 비어 있다.
        # 이런 카메라는 결과에서 뺀다. 넣어 두면 "좌석이 0개인 카메라"가 좌석 판정 루프에 섞이기 때문이다.
        seat_ids = cam.get("seat_ids", [])
        seat_lines = cam.get("seat_lines", {})
        if not seat_ids and not seat_lines:
            continue

        # seat_ids(이 카메라가 보는 좌석 목록)와 seat_lines(좌석별 ROI)는 짝이 맞아야 한다.
        # 한쪽에만 있으면 그 좌석은 판단이 안 되거나, 아무도 쓰지 않는 ROI가 된다.
        for seat_id in seat_ids:
            if seat_id not in seat_lines:
                problems.append(f"{name}: {seat_id}번 좌석의 seat_lines가 없습니다")
        for seat_id in seat_lines:
            if seat_id not in seat_ids:
                problems.append(f"{name}: {seat_id}번 seat_lines가 seat_ids에 없습니다")

        rois = {}
        for seat_id in seat_ids:
            if seat_id not in seat_lines:
                continue
            polygon = to_polygon_order(seat_lines[seat_id])
            # 점이 2개 이하면 넓이가 없어서 어떤 사람도 "안"에 들어갈 수 없다
            # (점을 모두 같은 곳에 찍었거나 한 줄 위에 찍은 경우)
            if len(polygon) < 3:
                problems.append(f"{name}: {seat_id}번 좌석 ROI의 서로 다른 점이 3개 미만입니다")
                continue
            rois[seat_id] = polygon
        seat_rois[name] = rois

    if problems:
        raise ValueError("좌석 설정에 문제가 있습니다:\n" + "\n".join(problems))
    return seat_rois


def to_polygon_order(points: list[list[int]]) -> list[list[int]]:
    """좌석 ROI의 점들을 테두리를 따라 한 바퀴 도는 순서로 바꾼다.

    cv2.convexHull은 점들을 모두 감싸는 가장 작은 볼록 다각형을 테두리 순서로 돌려준다.
    - "위쪽 선 2점 + 아래쪽 선 2점" 순서여도, 이미 다각형 순서여도 같은 모양이 나온다.
    - 같은 점이 두 번 들어 있으면 하나로 합쳐진다 (301호 24번 좌석 → 삼각형).

    좌석 ROI 전용이다: 좌석은 모두 볼록한 사각형이라 모양이 바뀌지 않지만,
    교탁·복도처럼 오목한(ㄱ자) ROI에 쓰면 오목한 부분이 메워져 모양이 망가진다.
    """
    hull = cv2.convexHull(np.array(points, dtype=np.int32))
    # convexHull 결과는 [[[x, y]], [[x, y]], ...] 모양의 numpy 배열이라
    # JSON과 같은 [[x, y], ...] 리스트로 되돌린다 (is_point_in_polygon이 받는 형식)
    return hull.reshape(-1, 2).tolist()


def cameras_by_seat(seat_rois: dict[str, dict[str, list[list[int]]]]) -> dict[str, list[str]]:
    """좌석 번호 → 그 좌석을 보는 카메라 이름 목록.

    예: {"12": ["CCTV 3", "CCTV 4"], "7": ["CCTV 3"], ...}

    두 가지에 쓴다 (CLAUDE.md "좌석별 착석 (기능 5)"):
    - 두 카메라에 겹쳐 보이는 좌석은 어느 한쪽이라도 감지하면 감지로 본다
    - 좌석을 볼 수 있는 카메라가 하나도 없으면 "카메라 연결 실패"로 표시한다
    """
    result = {}
    for camera_name, rois in seat_rois.items():
        for seat_id in rois:
            if seat_id not in result:
                result[seat_id] = []
            result[seat_id].append(camera_name)
    return result
