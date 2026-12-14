"""
연속 판정: 같은 결과가 confirm_count번 연속으로 나와야 조명 상태를 바꾼다.

왜 필요한가:
- 사람이 카메라 앞을 지나가거나, 적외선 모드로 바뀌는 몇 초 동안 사진 한 장이 틀리게 나올 수 있다.
- 한 번 틀린 판정으로 "조명 켜짐" 알림이 나가면 잘못된 알림이 된다.

규칙:
- 처음에는 "알 수 없음"으로 시작한다 (서버를 켜자마자 마지막 상태를 추측하지 않음)
- "알 수 없음" 판정(카메라가 모두 빠짐)은 세지도, 끊지도 않는다.
  카메라가 잠깐 끊긴 것 때문에 "켜짐 → 켜짐" 연속이 처음부터 다시 세어지지 않게 하기 위함이다.
- 단, unknown_after를 주면 "알 수 없음"이 그만큼 계속될 때 확정 상태도 "알 수 없음"으로 바꾼다.
  카메라가 전부 끊긴 뒤에도 마지막 "켜짐"을 들고 있어서 반복 알림이 몇 시간 이어진 일이 있었다
  (304호 2026-12-11 06:48~08:25). 운영은 카메라 끊김 알림과 같은 5분을 쓴다.
- 변화 후 반영 시간 = 판정 간격 × confirm_count. 목표가 3분 안이므로 1분 간격이면 2~3번까지 가능하다.
"""

from dataclasses import dataclass
from datetime import datetime, timedelta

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

    def __init__(self, room: str, confirm_count: int = 2, unknown_after: timedelta | None = None):
        if confirm_count < 1:
            raise ValueError("confirm_count는 1 이상이어야 합니다")
        self.room = room
        self.confirm_count = confirm_count
        self.unknown_after = unknown_after   # None이면 "알 수 없음"이 아무리 길어도 마지막 상태 유지
        self._unknown_since: datetime | None = None   # "알 수 없음" 판정이 이어지기 시작한 시각
        self.status = LightStatus.UNKNOWN   # 확정된 상태
        self._candidate: LightStatus | None = None  # 지금 연속으로 세고 있는 결과
        self._count = 0

    def update(self, reading: LightReading) -> LightChange | None:
        """판정 한 번을 반영한다. 확정 상태가 바뀌면 LightChange, 아니면 None."""
        if reading.status is LightStatus.UNKNOWN:
            return self._on_unknown(reading.captured_at)
        self._unknown_since = None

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

    def _on_unknown(self, at: datetime) -> LightChange | None:
        """"알 수 없음"이 unknown_after 넘게 이어지면 확정 상태를 "알 수 없음"으로 바꾼다."""
        if self._unknown_since is None:
            self._unknown_since = at
        if self.unknown_after is None or self.status is LightStatus.UNKNOWN:
            return None
        if at - self._unknown_since < self.unknown_after:
            return None
        change = LightChange(room=self.room, before=self.status, after=LightStatus.UNKNOWN, changed_at=at)
        self.status = LightStatus.UNKNOWN
        # 다시 보이기 시작하면 confirm_count번 처음부터 센다 (끊기기 전 연속을 이어 쓰지 않음)
        self._candidate = None
        self._count = 0
        return change
