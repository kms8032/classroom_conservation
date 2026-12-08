"""
YOLO-pose로 사진에서 사람을 찾는다 (기능 1·3·4·5가 함께 쓰는 검출 단계).

왜 ultralytics를 이 파일에 가두나?
- 판정 코드(presence/, seat/)가 ultralytics의 결과 객체(Results, Boxes, Keypoints)를 직접 다루면
  모델이나 라이브러리를 바꿀 때 판정 코드까지 고쳐야 한다. 여기서 Detection(평범한 파이썬 값)으로 바꿔 넘긴다.
- pytest에서 GPU·모델 없이 판정 로직을 시험할 수 있다 (Detection을 직접 만들어 넣으면 되므로).

신뢰도 기준을 여기서 나누지 않는 이유:
- 0.5 이상 확정 / 0.25~0.5 애매는 "판정"의 일이라 presence/person_count.py가 한다.
  여기서는 conf_min(0.25) 이상을 모두 돌려준다. 애매한 검출도 VLM 확인 대상으로 남겨야 하기 때문이다.
"""

from dataclasses import dataclass

import numpy as np

# COCO 키포인트 17개 중 판정에 쓰는 번호 (ultralytics pose 모델의 순서)
LEFT_HIP, RIGHT_HIP = 11, 12
PERSON_CLASS = 0   # COCO 클래스 0 = person


@dataclass(frozen=True)
class Detection:
    """사람 검출 하나. 좌표는 입력 사진의 픽셀 기준."""

    x1: float
    y1: float
    x2: float
    y2: float
    conf: float
    # 키포인트 17개의 (x, y, 신뢰도). pose가 아닌 모델이면 None
    keypoints: tuple[tuple[float, float, float], ...] | None = None


class PersonDetector:
    """YOLO-pose 모델을 한 번 불러 두고 사진마다 detect()를 부른다.

    model_path: 예 "yolo26x-pose.pt" (10월 실험 기본값). 파일이 없으면 ultralytics가 내려받는다
    imgsz: 10월 실험에서 1280이 640보다 먼 좌석 검출률이 높았다. 5060 속도 조건으로 최종 결정 (CLAUDE.md 미정)
    conf_min: 이보다 낮은 검출은 버린다. 애매(0.25~0.5)까지 받아야 하므로 0.25
    """

    def __init__(self, model_path: str = "yolo26x-pose.pt", imgsz: int = 1280,
                 conf_min: float = 0.25, device: str | None = None):
        from ultralytics import YOLO   # 무거운 import는 실제로 쓸 때만 (pytest에서 이 파일을 불러도 느려지지 않게)

        self.model = YOLO(model_path)
        self.imgsz = imgsz
        self.conf_min = conf_min
        self.device = device

    def detect(self, image: np.ndarray) -> list[Detection]:
        """BGR 사진 한 장 → 사람 검출 목록 (conf_min 이상)."""
        result = self.model(image, imgsz=self.imgsz, conf=self.conf_min, classes=[PERSON_CLASS],
                            device=self.device, verbose=False)[0]
        return to_detections(result)


def to_detections(result) -> list[Detection]:
    """ultralytics Results 하나 → Detection 목록.

    PersonDetector에서 떼어 낸 이유: 모델 없이 가짜 결과 객체로 변환만 시험할 수 있게 하기 위함이다.
    """
    boxes = result.boxes.xyxy.cpu().numpy()
    confs = result.boxes.conf.cpu().numpy()

    keypoints = None
    if result.keypoints is not None and result.keypoints.conf is not None:
        xy = result.keypoints.xy.cpu().numpy()        # (사람 수, 17, 2)
        kc = result.keypoints.conf.cpu().numpy()      # (사람 수, 17)
        keypoints = np.concatenate([xy, kc[..., None]], axis=2)   # (사람 수, 17, 3)

    detections = []
    for i, ((x1, y1, x2, y2), conf) in enumerate(zip(boxes, confs)):
        kpts = None
        if keypoints is not None:
            kpts = tuple((float(x), float(y), float(c)) for x, y, c in keypoints[i])
        detections.append(Detection(float(x1), float(y1), float(x2), float(y2), float(conf), kpts))
    return detections
