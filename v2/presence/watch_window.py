"""
감시 시간 (기능 1·3이 동작하는 시간).

기능정의서 용어 정의:
- 그날 수업이 있으면: 마지막 수업 종료 + 정리 시간(15분) 이후
- 수업이 없는 날: 하루 전체
이 계산은 presence/timetable.py의 Timetable.is_monitoring(now)가 한다 (feat/finetune-target 브랜치).
여기서는 그 메서드 하나만 요구한다 (Protocol) → 시간표 코드가 merge되기 전에도 시험용 가짜 시간표로 돌릴 수 있다.

덧붙인 규칙: 아침 개방(08:30) 전 새벽도 감시한다
- Timetable.is_monitoring은 "그날 마지막 수업 이후"만 본다. 그러면 수업이 있는 날의 00:00~08:30이 감시 밖이 된다.
- 그런데 전날 밤 22:00에 들어와 01:00에 나간 사람은 자정에 감시가 끊겨 퇴실 점검(=보고 누락 확인)을 못 한다.
- 기능정의서 "현장 운영 방식": 평일 08:30쯤 조교가 문을 연다 → 그 전까지는 닫혀 있어야 하는 시간이라 수업 외 시간이다.
- 그래서 "시간표상 감시 시간 또는 개방 시각 전"을 감시 시간으로 본다. (2026-12-10, 사용자 확인 필요)
"""

from datetime import datetime, time
from typing import Protocol

MORNING_OPEN = time(8, 30)   # 기능정의서: 평일 08:30쯤 조교가 문을 연다


class Schedule(Protocol):
    def is_monitoring(self, now: datetime) -> bool: ...


def is_watching(schedule: Schedule, now: datetime, morning_open: time = MORNING_OPEN) -> bool:
    return schedule.is_monitoring(now) or now.time() < morning_open
