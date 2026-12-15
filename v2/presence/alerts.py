"""
기능 1·3이 내보내는 알림 이벤트.

알림은 객체로만 돌려준다. 실제 슬랙 전송·SQLite 기록은 feat/slack이 이 객체를 받아서 한다
→ 판정 코드는 슬랙 없이 pytest·재생 시험을 할 수 있다.
"""

from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum


class AlertKind(Enum):
    """값은 SQLite·CSV에 그대로 적을 한국어 이름."""

    USAGE_START = "이용 시작"              # 기능 3: 감시 시간에 비어 있던 강의실에 사람이 들어옴
    USAGE_ONGOING = "이용 중"              # 기능 3: 감시 시간이 시작될 때 이미 사람이 있음
    USAGE_END = "이용 종료"                # 기능 3: 전원 퇴실 확정 (보고 인정 범위가 끝난 뒤 보고 여부와 함께)
    REPORT_CHECK = "문단속·보고 확인 요망"   # 기능 1: 조명 꺼짐 + 폐쇄 보고 없음
    LIGHT_ON = "조명 켜짐"                 # 기능 1·2: 조명 켜짐 + 폐쇄 보고 있음 (기기 미종료 확실)
    LIGHT_ON_10MIN = "조명 10분째 켜짐"     # 기능 1·2: 조명 켜짐 + 보고 없음, 10분 지남
    LIGHT_REPEAT = "조명 반복"             # 위 두 알림 뒤, 사람이 검출될 때까지 5분 간격
    REPORT_LATE = "늦은 보고 확인"          # 기능 1: 인정 범위가 끝난 뒤 폐쇄 보고가 옴 → 이 점검의 알림을 멈춤 (12-10 결정)
    REPORT_BUT_OCCUPIED = "보고 후 사람 있음"  # 기능 1: 폐쇄 보고 3분 뒤에도 사람이 검출됨 (시간 무관, 12-10 결정)
    CAMERA_DOWN = "카메라 끊김"            # 카메라 한 대가 5분 넘게 끊김 → 남은 카메라로 판정 (12-10 결정)
    CAMERA_UP = "카메라 복구"              # 끊김 알림을 냈던 카메라가 다시 연결됨
    CAMERA_ALL_DOWN = "카메라 전체 끊김"    # 강의실 카메라가 모두 5분 넘게 끊김 → 판정 중단


@dataclass(frozen=True)
class Alert:
    kind: AlertKind
    room: str
    at: datetime                       # 알림을 낸 판정 시각 (촬영 시각 기준)
    message: str                       # 채널에 그대로 올릴 문장
    details: dict = field(default_factory=dict)   # 기록·분석용 (마지막 검출, 보고 인정 범위 등)
    notify: bool = True                # False = 슬랙으로 보내지 않고 기록만 (다음 날 요약에 넣음, 조명 알림 상한 12-15 결정)


def hm(t: datetime) -> str:
    return f"{t:%H:%M}"


def duration_text(d: timedelta) -> str:
    """2시간 30분 / 45분."""
    minutes = int(d.total_seconds() // 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours}시간 {minutes}분" if hours else f"{minutes}분"
