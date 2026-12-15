"""
강의실 설정 JSON의 "light" 부분을 읽는다.

    "light": {
      "confirm_count": 2,
      "infrared_check": ["CCTV 1", "CCTV 2"],     ← 선택. 이 중 한 대라도 적외선이면 꺼짐
      "cameras": [
        {"name": "CCTV 4", "metric": "dark_pct", "on_when": "below", "threshold": 34.93, "basis": "..."},   ← 판정용
        {"name": "CCTV 1", "metric": "dark_pct", "on_when": "below", "threshold": 31.68, "basis": "..."}    ← 예비
      ]
    }

on_when은 지표가 어느 쪽일 때 켜짐인지다.
  "above" (기본): 값 >= threshold 이면 켜짐 — brightness, bright_pct처럼 불을 켜면 커지는 지표
  "below"       : 값 <= threshold 이면 켜짐 — dark_pct처럼 불을 켜면 작아지는 지표
같은 값(경계)은 두 방향 모두 켜짐으로 본다. scripts/light_transfer_eval.py의 채점 규칙과 맞춰야
문서에 적은 정확도와 운영 판정이 경계에서 어긋나지 않는다.

cameras는 순서가 곧 우선순위다. 앞 카메라가 빠지면 다음 카메라로 판단한다.
카메라마다 지표와 기준값이 따로인 이유: 카메라 위치에 따라 창문·복도 불빛이 보이는 정도가 달라서,
실험에서 카메라마다 잘 맞는 지표가 달랐기 때문이다.

infrared_check(선택)는 "적외선 여부만 보는" 카메라 목록이다. 판정용 카메라 하나만 보면, 그 카메라가
복도·창문 불빛 때문에 적외선으로 넘어가지 않을 때 꺼짐을 놓친다 (304호 2026-12-11 새벽).
조명이 켜져 있으면 어느 카메라도 적외선이 되지 않으므로(304호 켜짐 252장 모두 컬러), 여러 대 중
한 대라도 적외선이면 꺼짐으로 보는 것은 "켜짐을 꺼짐으로 틀리는" 위험을 거의 늘리지 않는다.
"""

import json
from dataclasses import dataclass, field
from pathlib import Path

from .measure import METRICS

ON_WHEN = ("above", "below")

CONFIG_DIR = Path(__file__).resolve().parent.parent / "config"


@dataclass(frozen=True)
class LightCameraRule:
    """카메라 한 대의 조명 판정 규칙: on_when 방향으로 metric 값이 threshold를 넘으면(같아도) 켜짐."""

    camera: str
    metric: str
    threshold: float
    on_when: str = "above"  # "above": 값 >= 기준값이면 켜짐, "below": 값 <= 기준값이면 켜짐
    exclude: list[list[float]] = field(default_factory=list)  # 제외 영역 (비율 좌표)
    basis: str = ""  # 이 기준값을 어디서 정했는지 (실험 이름, 사진 수, 정확도)


@dataclass(frozen=True)
class LightConfig:
    rules: list[LightCameraRule]   # 우선순위 순서 (첫 번째가 판정용 카메라)
    confirm_count: int = 2         # 같은 결과가 몇 번 연속으로 나와야 상태를 바꾸나
    infrared_check: list[str] = field(default_factory=list)   # 한 대라도 적외선이면 꺼짐 (비면 판정 카메라만 봄)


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
        # 오타("bellow")를 기본값으로 조용히 넘기면 판정이 거꾸로 되므로 여기서 막는다
        on_when = cam.get("on_when", "above")
        if on_when not in ON_WHEN:
            problems.append(f"{i}번째 카메라: on_when은 {ON_WHEN} 중 하나여야 합니다 (받은 값 {on_when!r})")
            continue
        rules.append(
            LightCameraRule(
                camera=cam["name"],
                metric=cam["metric"],
                threshold=float(cam["threshold"]),
                on_when=on_when,
                exclude=cam.get("exclude", []),
                basis=cam.get("basis", ""),
            )
        )
    if not rules and not problems:
        problems.append('"light"의 "cameras"가 비어 있습니다')

    confirm_count = int(light.get("confirm_count", 2))
    if confirm_count < 1:
        problems.append("confirm_count는 1 이상이어야 합니다")

    infrared_check = light.get("infrared_check", [])
    if not isinstance(infrared_check, list) or not all(isinstance(name, str) for name in infrared_check):
        problems.append('"infrared_check"는 카메라 이름 목록이어야 합니다 (예: ["CCTV 1", "CCTV 2"])')
        infrared_check = []

    if problems:
        raise ValueError("조명 설정에 문제가 있습니다:\n" + "\n".join(problems))
    return LightConfig(rules=rules, confirm_count=confirm_count, infrared_check=list(infrared_check))


def load_light_config(room: str) -> LightConfig:
    with open(CONFIG_DIR / f"classroom_{room}.json", encoding="utf-8") as f:
        return parse_light_config(json.load(f))
