"""
강의실 하나의 "사람 있음/없음"을 시간에 따라 확정한다 (기능 1·3의 공통 바탕).

    [알 수 없음] ─(연속 검출)→ [사람 있음] ─(3분 미검출)→ [비어 있음] ─(연속 검출)→ [사람 있음] ...
         └──────(3분 미검출)──────────────────────────→ [비어 있음]

규칙과 이유
- 입실: 사람이 enter_count번 연속 검출되면 확정. 한 번의 오검출(포스터·모니터 속 사람)로 "이용 시작" 알림이 나가지 않게 한다.
  빠진 카메라가 있어도 남은 카메라에서 사람이 잡히면 검출로 센다 (기능 3 ⑦).
- 퇴실: 마지막 검출 후 exit_after(3분) 동안 검출이 없으면 확정 (기능 1 판정 흐름 1).
- 빠진 카메라가 있는 묶음에서 0명이면 "아무도 없음"인지 "못 봤음"인지 모른다 → 퇴실을 확정하지 않는다 (기능 1).
  카메라가 빠졌던 시각부터 다시 exit_after를 센다. 그래서 카메라가 자주 끊기면 퇴실 확정(=알림)이 늦어진다 (알려진 대가).
- 시작은 "알 수 없음": 재시작 직후 마지막 상태를 추측하지 않는다 (CLAUDE.md: 실시간 상태는 파일에 남기지 않음).
  처음 본 시각부터 exit_after 동안 비어 있으면 "비어 있음"으로 확정한다.

이 클래스는 시계를 읽지 않는다. 관측마다 시각(at)을 받는다 → 스냅샷 재생과 pytest가 같은 코드로 돈다.
사진·YOLO도 모른다. "몇 명, 빠진 카메라"만 받는다.
"""

from dataclasses import dataclass
from datetime import datetime, timedelta
from enum import Enum

EXIT_AFTER = timedelta(minutes=3)   # 기능정의서 기능 1: 3분 동안 미검출 → 전원 퇴실
ENTER_COUNT = 2                     # 연속 검출 횟수 (초기값)


def people_present(detections_by_camera: dict, conf: float) -> int:
    """기능 1·3용 사람 수: conf 이상 검출을 카메라 구분 없이 센다 (ROI를 보지 않음).

    재실 인원(기능 4)은 좌석 ROI·구역 안만 세지만, 기능 1·3은 "강의실에 누가 있나"를 묻는다.
    좌석 ROI 사이 틈에 선 사람도 있음으로 봐야 퇴실을 잘못 확정하지 않는다.
    두 카메라에 같은 사람이 찍혀 2명이 돼도 "있음/없음" 판단에는 영향이 없다.
    """
    return sum(1 for dets in detections_by_camera.values() for d in dets if d.conf >= conf)


class Occupancy(Enum):
    UNKNOWN = "알 수 없음"
    EMPTY = "비어 있음"
    OCCUPIED = "사람 있음"


@dataclass(frozen=True)
class Observation:
    """같은 시각 묶음 하나의 인원 판정 결과 중 이 추적기에 필요한 것만."""

    at: datetime                 # 촬영 시각 (FrameBundle.captured_at)
    people: int                  # 확정 검출 인원 (CountResult.total)
    missing: tuple[str, ...] = ()   # 사진이 빠진 카메라
    blind: tuple[str, ...] = ()     # 5분 넘게 끊겨 빼고 판정하는 카메라 (camera_health). 판정에는 안 쓰고 알림 문구에만 씀

    @property
    def is_complete(self) -> bool:
        return not self.missing


@dataclass(frozen=True)
class Entered:
    first_seen: datetime    # 연속 검출의 첫 시각 = 이용 시작 시각
    confirmed_at: datetime


@dataclass(frozen=True)
class Exited:
    last_seen: datetime | None   # 마지막 검출 시각. "알 수 없음 → 비어 있음"이면 None (본 적 없음)
    confirmed_at: datetime


class PresenceTracker:
    def __init__(self, exit_after: timedelta = EXIT_AFTER, enter_count: int = ENTER_COUNT):
        if enter_count < 1:
            raise ValueError("enter_count는 1 이상이어야 합니다")
        self.exit_after = exit_after
        self.enter_count = enter_count
        self.status = Occupancy.UNKNOWN
        self.last_seen: datetime | None = None
        self._streak = 0                              # 비어 있음/알 수 없음 상태에서 연속 검출 수
        self._streak_start: datetime | None = None
        self._first_at: datetime | None = None        # 처음 받은 관측 시각 (알 수 없음 → 비어 있음 계산용)
        self._last_incomplete: datetime | None = None  # 마지막으로 카메라가 빠졌던 0명 관측 시각

    def update(self, obs: Observation) -> Entered | Exited | None:
        """관측 하나를 반영한다. 상태가 바뀌면 Entered/Exited, 아니면 None."""
        if self._first_at is None:
            self._first_at = obs.at

        if obs.people > 0:
            return self._on_seen(obs)
        return self._on_empty(obs)

    def _on_seen(self, obs: Observation) -> Entered | None:
        self.last_seen = obs.at
        self._last_incomplete = None   # 사람이 보였으면 그 전의 "못 봤음"은 상관없다
        if self.status is Occupancy.OCCUPIED:
            return None
        if self._streak == 0:
            self._streak_start = obs.at
        self._streak += 1
        if self._streak < self.enter_count:
            return None
        self.status = Occupancy.OCCUPIED
        event = Entered(first_seen=self._streak_start, confirmed_at=obs.at)
        self._streak, self._streak_start = 0, None
        return event

    def _on_empty(self, obs: Observation) -> Exited | None:
        self._streak, self._streak_start = 0, None    # 연속 검출이 끊겼다
        if not obs.is_complete:
            self._last_incomplete = obs.at            # 못 본 것일 수 있다 → 여기서부터 다시 센다
            return None
        if self.status is Occupancy.EMPTY:
            return None

        # 마지막 검출부터 센다 (본 적이 없으면 처음 관측부터). 카메라가 빠졌던 시각이 더 늦으면 그때부터
        since = self.last_seen or self._first_at
        if self._last_incomplete is not None and self._last_incomplete > since:
            since = self._last_incomplete
        if obs.at - since < self.exit_after:
            return None

        last_seen = self.last_seen if self.status is Occupancy.OCCUPIED else None
        self.status = Occupancy.EMPTY
        return Exited(last_seen=last_seen, confirmed_at=obs.at)
