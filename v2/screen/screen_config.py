"""
config/screens_<room>.json 읽기: 화면 ROI(다각형)와 판정 기준값.

왜 조명(classroom_<room>.json의 light)과 다른 파일인가
- 화면 ROI는 광각 카메라 한 대의 다각형 4개라 좌석·카메라 설정과 묶일 이유가 없다.
  교탁·복도 구역(zones_<room>.json)과 같은 방식으로 따로 둔다.

inset (0~1)
- 그린 다각형을 가운데 쪽으로 이 비율만큼 줄여서 잰다. 화면 테두리(검은 베젤)와 벽이 섞이면
  꺼진 화면과 켜진 화면의 차이가 줄어들기 때문이다. 0.85 = 가로·세로 85%만 사용.

rules
- "on":      켜짐/꺼짐. 화면 4대 중 하나라도 켜짐 쪽이면 켜짐 (일부만 켠 경우도 기기 미종료)
- "content": 켜진 화면 중 하나라도 자료 쪽이면 수업 자료
- 기준값은 scripts/screen_rule_eval.py의 하루 빼고 검증으로 정해서 적는다. 없으면 그 판정은 하지 않는다.
"""

import json
from dataclasses import dataclass
from pathlib import Path

CONFIG_DIR = Path(__file__).resolve().parent.parent / "config"


@dataclass(frozen=True)
class ScreenRule:
    metric: str       # screen/features.py의 METRICS 중 하나
    threshold: float
    on_when: str      # "above": 값이 기준값 이상이면 해당(켜짐/자료) / "below": 이하이면 해당

    def matches(self, value: float) -> bool:
        """경계값(같음)은 해당 쪽 — light_judge.is_on_side와 같은 규칙."""
        return value >= self.threshold if self.on_when == "above" else value <= self.threshold


@dataclass(frozen=True)
class ScreenConfig:
    room: str
    camera: str
    image_size: tuple[int, int]
    screens: dict[str, list[list[float]]]   # inset을 적용한 다각형 (원본 픽셀)
    on_rule: ScreenRule | None
    content_rule: ScreenRule | None
    confirm_count: int


def shrink(polygon: list[list[float]], inset: float) -> list[list[float]]:
    """다각형을 무게중심 쪽으로 줄인다. 화면은 볼록한 사각형이라 꼭짓점 평균을 중심으로 써도 된다."""
    cx = sum(p[0] for p in polygon) / len(polygon)
    cy = sum(p[1] for p in polygon) / len(polygon)
    return [[cx + (x - cx) * inset, cy + (y - cy) * inset] for x, y in polygon]


def parse_rule(raw: dict | None) -> ScreenRule | None:
    if not raw:
        return None
    if raw["on_when"] not in ("above", "below"):
        raise ValueError(f"on_when은 above/below 중 하나: {raw['on_when']!r}")
    return ScreenRule(metric=raw["metric"], threshold=float(raw["threshold"]), on_when=raw["on_when"])


def parse_screen_config(room: str, raw: dict) -> ScreenConfig:
    inset = float(raw.get("inset", 1.0))
    if not 0 < inset <= 1:
        raise ValueError(f"inset은 0보다 크고 1 이하: {inset}")
    screens = {name: shrink(points, inset) for name, points in raw["screens"].items()}
    if not screens:
        raise ValueError("screens가 비어 있습니다")
    rules = raw.get("rules", {})
    return ScreenConfig(
        room=room,
        camera=raw["camera"],
        image_size=tuple(raw["image_size"]),
        screens=screens,
        on_rule=parse_rule(rules.get("on")),
        content_rule=parse_rule(rules.get("content")),
        confirm_count=int(raw.get("confirm_count", 2)),
    )


def load_screen_config(room: str) -> ScreenConfig:
    with open(CONFIG_DIR / f"screens_{room}.json", encoding="utf-8") as f:
        return parse_screen_config(room, json.load(f))
