"""
광각 사진(3632x1632)용 검출: 천장 잘라 내기 + 가로 N조각 타일링 + 겹친 검출 합치기.

왜 필요한가 (experiments/count_wide.py에서 옮김, 그 파일은 고치지 않는 규칙이라 v2 형식으로 새로 작성):
- 광각 사진은 가로가 매우 길다. imgsz 1280으로 통째로 넣으면 약 1/3로 줄어 앞쪽(먼 곳) 사람이 몇 픽셀이 된다.
- 가로로 N조각 나눠 각각 넣으면 조각마다 덜 줄어든다. 대신 YOLO를 N번 돌리므로 N배 느리다.
- 위쪽 약 35%는 천장이라 사람이 있을 수 없다 → 잘라서 픽셀을 아낀다.

조각 경계에 걸친 사람은 두 조각에서 반쪽씩 잡힌다 → "작은 박스 기준 겹침 비율"로 같은 사람을 하나로 합친다.
IoU가 아니라 작은 박스 기준인 이유: 반쪽 박스와 온전한 박스는 IoU가 낮지만, 반쪽 박스는 거의 다 온전한 박스 안에 있다.
"""

import math

import numpy as np

from detect.person_detector import Detection, PersonDetector

CROP_TOP = 0.35      # 위에서 이 비율은 천장 (10월 실험 기본값)
OVERLAP = 0.15       # 조각끼리 겹치는 비율. 경계에 걸친 사람이 적어도 한 조각에는 온전히 들어오게
MERGE_THRESHOLD = 0.6   # 작은 박스의 이 비율 이상이 겹치면 같은 사람


def tile_spans(width: int, tiles: int, overlap: float = OVERLAP) -> list[tuple[int, int]]:
    """가로 [0, width)를 tiles개로, 서로 overlap만큼 겹치게 나눈 (시작, 끝) 목록."""
    if tiles <= 1:
        return [(0, width)]
    tile_w = min(width, math.ceil(width / tiles * (1 + overlap)))
    step = (width - tile_w) / (tiles - 1)
    return [(int(i * step), int(i * step) + tile_w) for i in range(tiles)]


def overlap_of_smaller(a: Detection, b: Detection) -> float:
    """겹친 넓이 / 작은 박스 넓이."""
    w = max(0.0, min(a.x2, b.x2) - max(a.x1, b.x1))
    h = max(0.0, min(a.y2, b.y2) - max(a.y1, b.y1))
    small = min((a.x2 - a.x1) * (a.y2 - a.y1), (b.x2 - b.x1) * (b.y2 - b.y1))
    return w * h / small if small > 0 else 0.0


def merge_detections(detections: list[Detection], threshold: float = MERGE_THRESHOLD) -> list[Detection]:
    """신뢰도 높은 순으로 보며, 이미 고른 검출과 많이 겹치면 같은 사람으로 보고 박스를 둘 다 감싸게 넓힌다.

    넓히는 이유: 경계에서 잘린 반쪽 박스가 신뢰도가 더 높을 수도 있어서, 고른 쪽 박스만 남기면 몸이 잘린다.
    신뢰도와 키포인트는 먼저 고른(신뢰도 높은) 검출 것을 쓴다.
    """
    kept: list[Detection] = []
    for det in sorted(detections, key=lambda d: -d.conf):
        idx = next((i for i, k in enumerate(kept) if overlap_of_smaller(det, k) >= threshold), None)
        if idx is None:
            kept.append(det)
        else:
            k = kept[idx]
            kept[idx] = Detection(min(k.x1, det.x1), min(k.y1, det.y1), max(k.x2, det.x2), max(k.y2, det.y2),
                                  k.conf, k.keypoints)
    return kept


def shift(det: Detection, dx: float, dy: float) -> Detection:
    """조각 좌표 → 원본 사진 좌표 (키포인트도 같이 옮긴다)."""
    kpts = None if det.keypoints is None else tuple((x + dx, y + dy, c) for x, y, c in det.keypoints)
    return Detection(det.x1 + dx, det.y1 + dy, det.x2 + dx, det.y2 + dy, det.conf, kpts)


def detect_wide(detector: PersonDetector, image: np.ndarray, tiles: int = 1,
                crop_top: float = CROP_TOP, overlap: float = OVERLAP) -> list[Detection]:
    """광각 사진 한 장 → 원본 좌표의 검출 목록. tiles=1이면 천장만 잘라 통째로 넣는다."""
    height, width = image.shape[:2]
    y0 = int(height * crop_top)
    region = image[y0:]
    detections = []
    for x0, x1 in tile_spans(width, tiles, overlap):
        detections += [shift(d, x0, y0) for d in detector.detect(region[:, x0:x1])]
    return merge_detections(detections) if tiles > 1 else detections
