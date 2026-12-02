"""
연속 판정: 같은 결과가 confirm_count번 연속으로 나와야 조명 상태를 바꾼다.

왜 필요한가:
- 사람이 카메라 앞을 지나가거나, 적외선 모드로 바뀌는 몇 초 동안 사진 한 장이 틀리게 나올 수 있다.
- 한 번 틀린 판정으로 "조명 켜짐" 알림이 나가면 잘못된 알림이 된다.

규칙:
- 처음에는 "알 수 없음"으로 시작한다 (서버를 켜자마자 마지막 상태를 추측하지 않음)
- "알 수 없음" 판정(카메라가 모두 빠짐)은 세지도, 끊지도 않는다.
  카메라가 잠깐 끊긴 것 때문에 "켜짐 → 켜짐" 연속이 처음부터 다시 세어지지 않게 하기 위함이다.
- 변화 후 반영 시간 = 판정 간격 × confirm_count. 목표가 3분 안이므로 1분 간격이면 2~3번까지 가능하다.
"""

from dataclasses import dataclass
from datetime import datetime

from .light_judge import LightReading
from .light_status import LightStatus


@dataclass(frozen=True)
class LightChange:
    """확정 상태가 바뀐 순간. 알림·기록은 이것을 보고 한다."""

    room: str
    before: LightStatus
    after: LightStatus
    changed_at: datetime   # 마지막으로 확인한 판정의 시각 (= 상태가 확정된 시각)


class LightTracker:
    """강의실 하나의 조명 상태를 연속 판정으로 관리한다."""

    def __init__(self, room: str, confirm_count: int = 2):
        if confirm_count < 1:
            raise ValueError("confirm_count는 1 이상이어야 합니다")
        self.room = room
        self.confirm_count = confirm_count
        self.status = LightStatus.UNKNOWN   # 확정된 상태
        self._candidate: LightStatus | None = None  # 지금 연속으로 세고 있는 결과
        self._count = 0

    def update(self, reading: LightReading) -> LightChange | None:
        """판정 한 번을 반영한다. 확정 상태가 바뀌면 LightChange, 아니면 None."""
        if reading.status is LightStatus.UNKNOWN:
            return None

        if reading.status is self._candidate:
            self._count += 1
        else:
            self._candidate = reading.status
            self._count = 1

        if self._count >= self.confirm_count and reading.status is not self.status:
            change = LightChange(
                room=self.room,
                before=self.status,
                after=reading.status,
                changed_at=reading.captured_at,
            )
            self.status = reading.status
            return change
        return None
