"""
config/zones_<room>.json에서 카메라별 구역 다각형(교탁·복도 등)을 읽는다.

좌석 ROI(seat/seat_roi_loader.py)와 따로 둔 이유:
- 구역은 좌석과 달리 오목한(ㄱ자) 모양일 수 있어, 좌석 로더처럼 볼록 다각형으로 감싸면 모양이 망가진다.
- 그래서 점 순서를 바꾸지 않고 그린 순서 그대로 쓴다 (그리는 도구가 테두리를 따라 찍게 되어 있다).

결과 모양:
    {"CCTV 5": Zones(image_size=(3632, 1632), polygons={"교탁": [[x, y], ...], "복도": [...]})}
"""

import json
from dataclasses import dataclass
from pathlib import Path

CONFIG_DIR = Path(__file__).resolve().parent.parent / "config"


@dataclass(frozen=True)
class Zones:
    """한 카메라의 구역들. image_size는 그린 사진 크기 (좌표가 이 크기 기준이라는 뜻)."""

    image_size: tuple[int, int]
    polygons: dict[str, list[list[int]]]


def load_zones(room: str) -> dict[str, Zones]:
    """구역 파일이 없으면 빈 dict (구역 없이 좌석만 세는 강의실도 동작하게)."""
    path = CONFIG_DIR / f"zones_{room}.json"
    if not path.exists():
        return {}
    raw = json.loads(path.read_text(encoding="utf-8"))
    return build_zones(raw)


def build_zones(raw: dict) -> dict[str, Zones]:
    """JSON dict → 카메라별 Zones. 파일 읽기와 나눈 이유는 테스트에서 dict를 바로 넣기 위함이다."""
    problems, result = [], {}
    for camera, entry in raw.items():
        if camera.startswith("_"):      # "_설명" 같은 메모 칸
            continue
        polygons = entry.get("zones", {})
        for name, points in polygons.items():
            if len(points) < 3:
                problems.append(f"{camera} {name}: 점이 {len(points)}개라 다각형이 아닙니다")
        width, height = entry["image_size"]
        result[camera] = Zones((int(width), int(height)), polygons)
    if problems:
        raise ValueError("구역 설정에 문제가 있습니다:\n" + "\n".join(problems))
    return result
