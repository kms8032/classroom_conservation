"""
강의실 설정 JSON의 "light" 부분을 읽는다.

    "light": {
      "confirm_count": 2,
      "cameras": [
        {"name": "CCTV 4", "metric": "bright_pct", "threshold": 13.4, "basis": "..."},   ← 판정용
        {"name": "CCTV 1", "metric": "brightness", "threshold": 109.8, "basis": "..."}   ← 예비
      ]
    }

cameras는 순서가 곧 우선순위다. 앞 카메라가 빠지면 다음 카메라로 판단한다.
카메라마다 지표와 기준값이 따로인 이유: 카메라 위치에 따라 창문·복도 불빛이 보이는 정도가 달라서,
실험에서 카메라마다 잘 맞는 지표가 달랐기 때문이다.
"""

import json
from dataclasses import dataclass, field
from pathlib import Path

from .measure import METRICS

CONFIG_DIR = Path(__file__).resolve().parent.parent / "config"


@dataclass(frozen=True)
class LightCameraRule:
    """카메라 한 대의 조명 판정 규칙: metric 값 >= threshold 이면 켜짐."""

    camera: str
    metric: str
    threshold: float
    exclude: list[list[float]] = field(default_factory=list)  # 제외 영역 (비율 좌표)
    basis: str = ""  # 이 기준값을 어디서 정했는지 (실험 이름, 사진 수, 정확도)


@dataclass(frozen=True)
class LightConfig:
    rules: list[LightCameraRule]   # 우선순위 순서 (첫 번째가 판정용 카메라)
    confirm_count: int = 2         # 같은 결과가 몇 번 연속으로 나와야 상태를 바꾸나


def parse_light_config(config: dict) -> LightConfig:
    """강의실 설정 dict → LightConfig. 잘못된 값은 한 번에 모아서 알려준다."""
    light = config["classrooms"][0].get("light")
    if not light:
        raise ValueError('설정에 "light" 항목이 없습니다')

    problems = []
    rules = []
    for i, cam in enumerate(light.get("cameras", []), start=1):
        if cam.get("metric") not in METRICS:
            problems.append(f"{i}번째 카메라: 알 수 없는 지표 {cam.get('metric')!r}")
            continue
        rules.append(
            LightCameraRule(
                camera=cam["name"],
                metric=cam["metric"],
                threshold=float(cam["threshold"]),
                exclude=cam.get("exclude", []),
                basis=cam.get("basis", ""),
            )
        )
    if not rules and not problems:
        problems.append('"light"의 "cameras"가 비어 있습니다')

    confirm_count = int(light.get("confirm_count", 2))
    if confirm_count < 1:
        problems.append("confirm_count는 1 이상이어야 합니다")

    if problems:
        raise ValueError("조명 설정에 문제가 있습니다:\n" + "\n".join(problems))
    return LightConfig(rules=rules, confirm_count=confirm_count)


def load_light_config(room: str) -> LightConfig:
    with open(CONFIG_DIR / f"classroom_{room}.json", encoding="utf-8") as f:
        return parse_light_config(json.load(f))
