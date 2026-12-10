"""
묶음 한 개 → 중앙 모니터 상태 한 번.

판정 순서
1. 광각 카메라가 빠졌으면 "알 수 없음"
2. 화면마다 on 규칙으로 켜짐/꺼짐 → 하나라도 켜짐이면 켜짐
   (일부만 켠 것도 기기 미종료이고, 사람이 화면 하나를 가려도 다른 화면으로 판단할 수 있다)
3. 켜져 있으면, 화면 4대 중 하나라도 content 규칙에 맞으면 "수업 자료", 아니면 "바탕화면"
   ("켜진 화면 중"으로 좁히지 않는 이유: 채점 스크립트(screen_rule_eval)와 똑같은 계산이어야 잰 정확도가
    운영과 같다. 꺼진 검은 화면은 흰 바탕·윤곽선 지표가 낮아 content 규칙에 거의 걸리지 않는다)
   content 규칙이 아직 없으면(기준값 미정) 켜짐은 DESKTOP으로 내고 on_only=True를 붙인다
   → 이때는 켜짐/꺼짐만 믿고, 바탕화면/자료 구분은 쓰지 않는다

적외선
- 조명과 달리 "적외선이면 꺼짐"으로 확정하지 않는다. 화면은 스스로 빛을 내서 불이 꺼진 방(적외선)에서도
  켜져 있을 수 있다. 적외선 여부는 기록만 하고, 정확도를 적외선/컬러로 나눠 본다.
"""

from dataclasses import dataclass, field
from datetime import datetime

from frames.frame import FrameBundle
from light.measure import measure as measure_light

from .features import ScreenFeatures, measure_screens
from .screen_config import ScreenConfig
from .screen_status import ScreenStatus


@dataclass(frozen=True)
class ScreenReading:
    """판정 한 번의 결과와 근거 (오판 분석·기준값 근처 수집에 쓴다)."""

    room: str
    captured_at: datetime
    status: ScreenStatus
    on_screens: tuple[str, ...] = ()        # 켜짐으로 본 화면 이름
    content_screens: tuple[str, ...] = ()   # 자료로 본 화면 이름
    on_only: bool = False                   # content 기준값이 없어 켜짐/꺼짐만 판단했나
    infrared: bool | None = None
    features: dict[str, ScreenFeatures] = field(default_factory=dict)
    source: str | None = None


def judge_screen(bundle: FrameBundle, config: ScreenConfig) -> ScreenReading:
    if config.on_rule is None:
        raise ValueError(f"{config.room}호 화면 켜짐 기준값(rules.on)이 없습니다 — scripts/screen_rule_eval.py로 먼저 정하세요")
    frame = bundle.frames.get(config.camera)
    if frame is None:
        return ScreenReading(room=bundle.room, captured_at=bundle.captured_at, status=ScreenStatus.UNKNOWN)

    image = frame.image
    if (image.shape[1], image.shape[0]) != tuple(config.image_size):
        # 크기가 다르면 카메라 설정이 바뀐 것. 조용히 비율로 맞추면 ROI가 엉뚱한 곳을 본다 (person_count와 같은 원칙)
        raise ValueError(f"{config.camera} 사진 크기 {image.shape[1]}x{image.shape[0]} ≠ ROI 기준 {config.image_size}")

    features = measure_screens(image, config.screens)
    on = tuple(n for n, f in features.items() if config.on_rule.matches(f.get(config.on_rule.metric)))
    content: tuple[str, ...] = ()
    on_only = False
    if not on:
        status = ScreenStatus.OFF
    elif config.content_rule is None:
        status, on_only = ScreenStatus.DESKTOP, True
    else:
        content = tuple(n for n, f in features.items() if config.content_rule.matches(f.get(config.content_rule.metric)))
        status = ScreenStatus.CONTENT if content else ScreenStatus.DESKTOP

    return ScreenReading(
        room=bundle.room,
        captured_at=bundle.captured_at,
        status=status,
        on_screens=on,
        content_screens=content,
        on_only=on_only,
        infrared=measure_light(image).is_infrared,
        features=features,
        source=str(frame.path) if frame.path is not None else frame.source,
    )
