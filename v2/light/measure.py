"""
사진 한 장에서 조명 판단용 픽셀 지표를 잰다.

experiments/light_pixel.py 의 measure()를 v2로 옮긴 것이다.
기준값(예: bright_pct 13.4)은 그 실험에서 정했으므로, 계산 방법을 바꾸면 기준값이 맞지 않게 된다.
그래서 실험과 똑같이 PIL로 줄이고(thumbnail 480) PIL로 흑백·HSV 변환을 한다.
(OpenCV로 바꾸면 줄이는 방식과 변환 공식이 조금 달라서 값이 미세하게 바뀐다)

지표:
  brightness  평균 밝기 (0~255)
  contrast    밝기의 표준편차
  dark_pct    어두운 픽셀(밝기 60 미만) 비율 %
  bright_pct  밝은 픽셀(밝기 200 이상) 비율 %
  saturation  평균 채도. 낮으면 흑백 = 적외선 모드
"""

from dataclasses import dataclass

import numpy as np
from PIL import Image

DARK = 60        # 이 밝기 미만이면 "어두운 픽셀"
BRIGHT = 200     # 이 밝기 이상이면 "밝은 픽셀"
GRAY_SAT = 12    # 평균 채도가 이보다 낮으면 흑백(적외선) 사진으로 본다 (실험 common.py와 같은 값)
THUMB_SIZE = 480  # 속도를 위해 긴 변을 480으로 줄여서 계산 (실험과 같은 값)

METRICS = ("brightness", "contrast", "dark_pct", "bright_pct")


@dataclass(frozen=True)
class LightMetrics:
    brightness: float
    contrast: float
    dark_pct: float
    bright_pct: float
    saturation: float

    @property
    def is_infrared(self) -> bool:
        """흑백(적외선) 사진인가. 실험에서 흑백 사진 210장이 모두 '꺼짐'이었다 (301호 cam1~4)."""
        return self.saturation < GRAY_SAT

    def get(self, metric: str) -> float:
        """지표 이름으로 값을 꺼낸다. 설정 JSON에 지표 이름을 문자열로 적기 때문에 필요하다."""
        if metric not in METRICS:
            raise ValueError(f"알 수 없는 지표입니다: {metric!r} (사용 가능: {', '.join(METRICS)})")
        return getattr(self, metric)


def keep_mask(height: int, width: int, exclude: list[list[float]]) -> np.ndarray:
    """제외 영역은 False, 나머지는 True인 마스크.

    exclude: [[왼쪽x, 위y, 오른쪽x, 아래y], ...] 사진 크기에 대한 비율(0~1).
    복도 불빛이 들어오는 창문처럼, 강의실 조명과 상관없이 밝아지는 곳을 뺄 때 쓴다.
    """
    mask = np.ones((height, width), dtype=bool)
    for x1, y1, x2, y2 in exclude:
        mask[int(y1 * height):int(y2 * height), int(x1 * width):int(x2 * width)] = False
    return mask


def measure(image_bgr: np.ndarray, exclude: list[list[float]] | None = None) -> LightMetrics:
    """OpenCV 이미지(BGR) 한 장 → 픽셀 지표."""
    # FrameSource는 OpenCV(BGR) 배열을 주므로 RGB로 바꿔 PIL 이미지로 만든다
    img = Image.fromarray(image_bgr[:, :, ::-1])
    img.thumbnail((THUMB_SIZE, THUMB_SIZE))

    gray = np.asarray(img.convert("L"), dtype=np.float32)
    sat = np.asarray(img.convert("HSV"), dtype=np.float32)[:, :, 1]
    g = gray[keep_mask(*gray.shape, exclude or [])]

    return LightMetrics(
        brightness=round(float(g.mean()), 1),
        contrast=round(float(g.std()), 1),
        dark_pct=round(float((g < DARK).mean() * 100), 2),
        bright_pct=round(float((g >= BRIGHT).mean() * 100), 2),
        # 흑백 판별은 제외 영역과 상관없이 사진 전체로 한다 (실험과 같은 기준)
        saturation=round(float(sat.mean()), 1),
    )
