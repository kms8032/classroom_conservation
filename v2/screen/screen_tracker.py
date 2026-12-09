"""
연속 판정: 같은 결과가 confirm_count번 연속으로 나와야 화면 상태를 바꾼다 (light/light_tracker.py와 같은 규칙).

왜 필요한가
- 사람이 화면 앞을 지나가거나 강사가 잠깐 창을 바꾸면 한 장이 틀리게 나올 수 있다.
- 기능 6의 알림은 "사람이 없는데 모니터가 켜져 있음"이라 몇 분 늦어도 되지만, 잘못된 알림은 피해야 한다.

LightTracker를 그대로 쓰지 않은 이유
- 상태 종류가 다르다 (켜짐/꺼짐 둘 → 꺼짐/바탕화면/수업 자료 셋). 공통 부모를 만들 만큼 코드가 길지 않아
  읽기 쉬운 쪽(각자 한 파일)을 골랐다. 셋째 추적기가 생기면 그때 합친다.
"""

from dataclasses import dataclass
from datetime import datetime

from .screen_judge import ScreenReading
from .screen_status import ScreenStatus


@dataclass(frozen=True)
class ScreenChange:
    room: str
    before: ScreenStatus
    after: ScreenStatus
    changed_at: datetime


class ScreenTracker:
    """강의실 하나의 화면 상태. 처음엔 알 수 없음, '알 수 없음' 판정은 세지도 끊지도 않는다."""

    def __init__(self, room: str, confirm_count: int = 2):
        if confirm_count < 1:
            raise ValueError("confirm_count는 1 이상이어야 합니다")
        self.room = room
        self.confirm_count = confirm_count
        self.status = ScreenStatus.UNKNOWN
        self._candidate: ScreenStatus | None = None
        self._count = 0

    def update(self, reading: ScreenReading) -> ScreenChange | None:
        if reading.status is ScreenStatus.UNKNOWN:
            return None
        if reading.status is self._candidate:
            self._count += 1
        else:
            self._candidate, self._count = reading.status, 1
        if self._count >= self.confirm_count and reading.status is not self.status:
            change = ScreenChange(self.room, self.status, reading.status, reading.captured_at)
            self.status = reading.status
            return change
        return None
