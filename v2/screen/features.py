"""
화면 ROI 한 개의 픽셀 특징.

지표 (화면 다각형 안 픽셀만):
  brightness  평균 밝기 (0~255). 꺼진 화면은 검은 유리라 어둡다
  contrast    밝기 표준편차. 내용이 있는 화면은 밝고 어두운 부분이 섞여 크다
  saturation  평균 채도 (0~255, OpenCV HSV). 바탕화면 그림은 색이 진하고, 판서·문서는 흰 바탕이라 낮다
  bright_pct  밝은 픽셀(200 이상) 비율 %
  dark_pct    어두운 픽셀(60 미만) 비율 %
  white_pct   "흰 바탕" 픽셀(밝기 180 이상, 채도 40 미만) 비율 %. 판서·문서·슬라이드의 흰 바탕을 노린 지표
  edge_pct    윤곽선(Canny) 픽셀 비율 %. 글씨·도형이 많을수록 크다

일부러 하지 않는 것
- 특정 바탕화면 색(파란 윈도우 그림)을 찾는 지표는 만들지 않는다. 10월·11월은 파란 그림, 12월은 산 사진으로
  바탕화면이 바뀌었다. 그림에 맞춘 규칙은 바탕화면을 바꾸는 순간 틀린다.

왜 원본을 절반으로 줄여서 재나
- 광각 원본(3632x1632)의 화면 하나가 수십만 픽셀이다. 평균·비율 지표는 절반으로 줄여도 거의 같고
  1분 주기 안에서 시간을 아낄 수 있다. 윤곽선은 줄이면 약해지므로 기준값은 이 계산 방식 그대로 정해야 한다.
"""

from dataclasses import dataclass

import cv2
import numpy as np

SCALE = 0.5        # 원본에서 줄이는 비율 (기준값은 이 값으로 정했으므로 바꾸면 다시 정해야 한다)
BRIGHT = 200
DARK = 60
WHITE_V, WHITE_S = 180, 40
CANNY_LOW, CANNY_HIGH = 100, 200
EDGE_MARGIN = 3    # 다각형 테두리 자체가 윤곽선으로 잡히지 않게 마스크를 이만큼(줄인 픽셀) 안쪽으로 깎는다

METRICS = ("brightness", "contrast", "saturation", "bright_pct", "dark_pct", "white_pct", "edge_pct")


@dataclass(frozen=True)
class ScreenFeatures:
    brightness: float
    contrast: float
    saturation: float
    bright_pct: float
    dark_pct: float
    white_pct: float
    edge_pct: float

    def get(self, metric: str) -> float:
        """설정 JSON에 지표 이름을 문자열로 적기 때문에 이름으로 꺼낸다."""
        if metric not in METRICS:
            raise ValueError(f"알 수 없는 지표입니다: {metric!r} (사용 가능: {', '.join(METRICS)})")
        return getattr(self, metric)


def polygon_mask(height: int, width: int, polygon: list[list[float]]) -> np.ndarray:
    mask = np.zeros((height, width), np.uint8)
    cv2.fillPoly(mask, [np.round(np.array(polygon)).astype(np.int32)], 1)
    return mask.astype(bool)


def measure_screen(image_bgr: np.ndarray, polygon: list[list[float]]) -> ScreenFeatures:
    """원본 이미지 + 원본 픽셀 기준 다각형 → 특징. 다각형이 둘러싼 사각형만 잘라 계산한다."""
    pts = np.array(polygon, dtype=np.float64)
    x0, y0 = np.floor(pts.min(axis=0)).astype(int)
    x1, y1 = np.ceil(pts.max(axis=0)).astype(int)
    h, w = image_bgr.shape[:2]
    x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, w), min(y1, h)
    if x1 <= x0 or y1 <= y0:
        raise ValueError(f"화면 다각형이 사진({w}x{h}) 밖에 있습니다: {polygon}")

    crop = image_bgr[y0:y1, x0:x1]
    crop = cv2.resize(crop, None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_AREA)
    local = (pts - [x0, y0]) * SCALE
    mask = polygon_mask(*crop.shape[:2], local.tolist())
    if not mask.any():
        raise ValueError(f"화면 다각형 안에 픽셀이 없습니다: {polygon}")

    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    sat = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)[:, :, 1]
    g, s = gray[mask].astype(np.float32), sat[mask].astype(np.float32)

    edges = cv2.Canny(gray, CANNY_LOW, CANNY_HIGH) > 0
    inner = cv2.erode(mask.astype(np.uint8), np.ones((2 * EDGE_MARGIN + 1,) * 2, np.uint8)).astype(bool)
    edge_area = inner if inner.any() else mask

    return ScreenFeatures(
        brightness=round(float(g.mean()), 1),
        contrast=round(float(g.std()), 1),
        saturation=round(float(s.mean()), 1),
        bright_pct=round(float((g >= BRIGHT).mean() * 100), 2),
        dark_pct=round(float((g < DARK).mean() * 100), 2),
        white_pct=round(float(((g >= WHITE_V) & (s < WHITE_S)).mean() * 100), 2),
        edge_pct=round(float(edges[edge_area].mean() * 100), 2),
    )


def measure_screens(image_bgr: np.ndarray, screens: dict[str, list[list[float]]]) -> dict[str, ScreenFeatures]:
    return {name: measure_screen(image_bgr, polygon) for name, polygon in screens.items()}
