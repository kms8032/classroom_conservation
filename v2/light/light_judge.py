"""
카메라 묶음(FrameBundle) 한 개 → 조명 판정 한 번.

판정 순서 (기능정의서 기능 2 ③):
  0. 설정에 infrared_check가 있으면, 그 카메라 중 한 대라도 적외선이면 → 꺼짐 확정
     (판정용 카메라가 복도 불빛 때문에 적외선으로 넘어가지 않는 경우 대비, 304호 2026-12-11)
  1. 판정용 카메라가 묶음에 없으면 예비 카메라로 넘어간다
  2. 그 카메라가 적외선(흑백) 모드면 → 꺼짐 확정
     (적외선은 카메라가 "어둡다"고 판단해야 켜지므로, 조명이 켜진 강의실에서는 켜지지 않는다)
  3. 아니면 → 픽셀 지표가 기준값을 켜짐 쪽으로 넘으면(같아도) 켜짐, 아니면 꺼짐
     켜짐 쪽은 설정의 on_when이 정한다 (brightness는 클수록, dark_pct는 작을수록 켜짐)
  4. 쓸 수 있는 카메라가 하나도 없으면 → 알 수 없음

여기서는 "한 번의 판정"만 한다. 같은 결과가 연속으로 나와야 상태를 바꾸는 일은 LightTracker가 한다.
나눈 이유: 한 번의 판정은 정답지로 정확도를 잴 수 있고, 연속 판정은 시간 흐름이 있어야 의미가 있어서
시험하는 방법이 다르기 때문이다.
"""

from dataclasses import dataclass
from datetime import datetime

from frames import FrameBundle

from .light_config import LightCameraRule, LightConfig
from .light_status import LightStatus
from .measure import LightMetrics, measure


@dataclass(frozen=True)
class LightReading:
    """조명 판정 한 번의 결과. 근거(어느 카메라, 어떤 값)를 함께 남겨 오판 분석에 쓴다."""

    room: str
    captured_at: datetime
    status: LightStatus
    camera: str | None = None       # 판정에 쓴 카메라 (알 수 없음이면 None)
    used_backup: bool = False       # 판정용 카메라가 빠져서 예비 카메라를 썼나
    infrared: bool | None = None
    metric: str | None = None
    value: float | None = None      # 그 카메라의 지표 값
    threshold: float | None = None
    on_when: str | None = None      # 켜짐 방향 ("above" / "below")
    source: str | None = None       # 판정에 쓴 사진 출처 (스냅샷 경로 또는 "rtsp")

    @property
    def margin(self) -> float | None:
        """기준값과의 차이. 방향과 상관없이 "양수 = 켜짐 쪽, 음수 = 꺼짐 쪽"으로 맞춘다.
        0에 가까울수록 애매한 판정 (오판 모니터링의 "기준값 근처" 수집에 쓴다).
        부호를 통일하는 이유: 기록을 읽을 때 지표마다 해석을 바꾸지 않아도 되게.
        적외선으로 확정한 판정은 지표를 보지 않았으므로 None."""
        if self.value is None or self.threshold is None or self.infrared:
            return None
        diff = self.value - self.threshold
        return round(-diff if self.on_when == "below" else diff, 2)


def is_on_side(value: float, rule: LightCameraRule) -> bool:
    """지표 값이 켜짐 쪽인가. 경계값(같음)은 켜짐 — 채점 스크립트의 (값-기준값)*방향 >= 0 과 같은 규칙."""
    if rule.on_when == "below":
        return value <= rule.threshold
    return value >= rule.threshold


def judge_light(bundle: FrameBundle, config: LightConfig) -> LightReading:
    """묶음 한 개로 조명을 한 번 판정한다."""
    infrared = infrared_reading(bundle, config)
    if infrared is not None:
        return infrared

    for index, rule in enumerate(config.rules):
        frame = bundle.frames.get(rule.camera)
        if frame is None:
            continue  # 이 카메라가 빠졌으면 다음(예비) 카메라로

        metrics: LightMetrics = measure(frame.image, rule.exclude)
        value = metrics.get(rule.metric)
        if metrics.is_infrared:
            status = LightStatus.OFF
        else:
            status = LightStatus.ON if is_on_side(value, rule) else LightStatus.OFF

        return LightReading(
            room=bundle.room,
            captured_at=bundle.captured_at,
            status=status,
            camera=rule.camera,
            used_backup=index > 0,
            infrared=metrics.is_infrared,
            metric=rule.metric,
            value=value,
            threshold=rule.threshold,
            on_when=rule.on_when,
            # 스냅샷이면 파일 경로, RTSP면 "rtsp" (어느 사진으로 판정했는지 되짚기 위함)
            source=str(frame.path) if frame.path is not None else frame.source,
        )

    return LightReading(room=bundle.room, captured_at=bundle.captured_at, status=LightStatus.UNKNOWN)


def infrared_reading(bundle: FrameBundle, config: LightConfig) -> LightReading | None:
    """infrared_check 카메라 중 적외선인 첫 카메라로 "꺼짐" 판정을 만든다. 없으면 None (다음 단계로).

    판정용 카메라도 이 목록에 있으면 같은 사진을 두 번 재게 되지만, 10초 간격 판정에서는 무시할 만하다.
    """
    for camera in config.infrared_check:
        frame = bundle.frames.get(camera)
        if frame is None:
            continue
        if measure(frame.image).is_infrared:
            return LightReading(
                room=bundle.room,
                captured_at=bundle.captured_at,
                status=LightStatus.OFF,
                camera=camera,
                used_backup=bool(config.rules) and camera != config.rules[0].camera,
                infrared=True,
                source=str(frame.path) if frame.path is not None else frame.source,
            )
    return None
