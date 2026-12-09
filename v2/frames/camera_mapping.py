"""
스냅샷 폴더 이름("cam1")을 논리 카메라 ID("CCTV 1")로 바꾸는 날짜 구간별 매핑.

왜 필요한가?
- 301호는 카메라 IP를 다시 부여하면서 수집 폴더 번호가 바뀌었다.
  예: 10월에 cam1 폴더에 쌓이던 카메라가 지금은 다른 폴더에 쌓인다.
- 좌석 ROI(classroom_301.json의 "CCTV 1~4")는 10월 번호 기준이다.
  폴더 이름을 그대로 카메라 ID로 쓰면, 바뀐 뒤의 사진에 다른 카메라의 ROI가 씌워진다.
  오류도 안 나고 정확도만 조용히 떨어지는 가장 찾기 어려운 종류의 버그다.
- 그래서 "어느 날짜에 어느 폴더가 어느 카메라인가"를 config/cameras.json에 적어 두고 여기서만 읽는다.

논리 카메라 ID는 classroom_<room>.json의 name(10월 번호)과 같은 값을 쓴다.

구간 규칙:
- from: 이 날짜부터 (포함). null이면 처음부터
- until: 이 날짜 전까지 (포함 안 함). null이면 지금까지
  until을 "포함 안 함"으로 둔 이유: 다음 구간의 from과 같은 날짜를 적으면 빈틈도 겹침도 없이 이어진다.
- 날짜가 아직 정해지지 않은 구간은 "미정"으로 적는다. 그 강의실을 읽으려 하면 오류를 낸다.
  모르는 날짜를 추측해서 채우면 위의 "조용한 버그"가 생기기 때문이다.
"""

import json
from dataclasses import dataclass
from datetime import date
from pathlib import Path

CONFIG_PATH = Path(__file__).resolve().parent.parent / "config" / "cameras.json"


class CameraMappingError(ValueError):
    """매핑 설정이 없거나, 날짜가 정해지지 않았거나, 구간이 겹칠 때."""


@dataclass(frozen=True)
class MappingPeriod:
    """한 날짜 구간 동안의 폴더 → 카메라 ID 대응."""

    start: date | None         # 포함. None이면 처음부터
    until: date | None         # 포함 안 함. None이면 지금까지
    folders: dict[str, str]    # 폴더 이름 → 논리 카메라 ID

    def covers(self, day: date) -> bool:
        if self.start is not None and day < self.start:
            return False
        if self.until is not None and day >= self.until:
            return False
        return True


class CameraMapping:
    """강의실별 날짜 구간 매핑을 들고 있다가, (강의실, 날짜)를 물으면 그날의 폴더 대응을 돌려준다."""

    def __init__(self, raw: dict):
        """raw: cameras.json을 읽은 dict. 강의실마다 {"periods": [...]}.

        강의실별 검사는 그 강의실을 처음 물을 때 한다.
        301호 날짜가 미정이어도 304호는 쓸 수 있게 하기 위함이다.
        """
        self._raw = raw
        self._periods: dict[str, list[MappingPeriod]] = {}

    @classmethod
    def from_file(cls, path: str | Path = CONFIG_PATH) -> "CameraMapping":
        with open(path, encoding="utf-8") as f:
            return cls(json.load(f))

    def camera_ids(self, room: str) -> list[str]:
        """이 강의실에 있었던 모든 논리 카메라 ID (정렬). 빠진 카메라를 계산하는 기준이 된다."""
        ids = {cam for period in self._room_periods(room) for cam in period.folders.values()}
        return sorted(ids)

    def folders_on(self, room: str, day: date) -> dict[str, str]:
        """그날의 폴더 이름 → 카메라 ID. 그날을 덮는 구간이 없으면 오류."""
        for period in self._room_periods(room):
            if period.covers(day):
                return period.folders
        raise CameraMappingError(
            f"{room}호 {day}의 카메라 번호 매핑이 config/cameras.json에 없습니다"
        )

    # ──────────────────────────────────────────────
    # 내부: 설정 읽기와 검사
    # ──────────────────────────────────────────────
    def _room_periods(self, room: str) -> list[MappingPeriod]:
        if room not in self._periods:
            self._periods[room] = self._parse_room(room)
        return self._periods[room]

    def _parse_room(self, room: str) -> list[MappingPeriod]:
        if room not in self._raw:
            raise CameraMappingError(f"config/cameras.json에 {room}호 설정이 없습니다")

        periods = [
            MappingPeriod(
                start=_parse_day(item.get("from"), room),
                until=_parse_day(item.get("until"), room),
                folders=dict(item["folders"]),
            )
            for item in self._raw[room]["periods"]
        ]
        for period in periods:
            _check_period(room, period)
        _check_no_overlap(room, periods)
        return periods


def _parse_day(text: str | None, room: str) -> date | None:
    if text is None:
        return None
    try:
        return date.fromisoformat(text)
    except ValueError:
        # "미정"도 여기로 온다. 일부러 멈춰서 사람이 날짜를 확인하게 한다
        raise CameraMappingError(
            f"{room}호 카메라 매핑의 날짜가 정해지지 않았습니다: {text!r} "
            "(config/cameras.json에 YYYY-MM-DD로 적어 주세요)"
        ) from None


def _check_period(room: str, period: MappingPeriod) -> None:
    if period.start and period.until and period.start >= period.until:
        raise CameraMappingError(f"{room}호 구간의 from이 until보다 늦습니다: {period}")
    # 두 폴더가 같은 카메라를 가리키면, 한 묶음에 같은 카메라 사진이 두 장 생긴다
    ids = list(period.folders.values())
    if len(ids) != len(set(ids)):
        raise CameraMappingError(f"{room}호 한 구간 안에서 카메라 ID가 겹칩니다: {period.folders}")


def _check_no_overlap(room: str, periods: list[MappingPeriod]) -> None:
    """구간이 겹치면 같은 날짜에 대응이 두 개라 어느 쪽이 맞는지 정할 수 없다."""
    # None(처음부터)은 가장 이른 날짜로 놓고 정렬한다
    ordered = sorted(periods, key=lambda p: p.start or date.min)
    for before, after in zip(ordered, ordered[1:]):
        before_end = before.until or date.max
        after_start = after.start or date.min
        if after_start < before_end:
            raise CameraMappingError(f"{room}호 매핑 구간이 겹칩니다: {before} / {after}")
