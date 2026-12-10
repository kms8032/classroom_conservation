"""
분류된 슬랙 보고를 모아 두고 "이 강의실에 이 시간 범위 안의 폐쇄 보고가 있나"에 답한다.

판정 코드(RoomWatcher)는 슬랙을 직접 모른다. 이 클래스만 보면 되게 해서
- 운영: 슬랙에서 받은 메시지를 add
- 재생 시험: 날짜가 있는 슬랙 기록 파일을 통째로 add
두 경우를 같은 판정 코드로 돌린다 (FrameSource와 같은 생각).
"""

from collections import defaultdict
from datetime import datetime

from .report_classifier import ReportKind, SlackReport


class ReportLog:
    def __init__(self, reports: list[SlackReport] | None = None):
        self._closures: dict[str, list[datetime]] = defaultdict(list)
        for report in reports or []:
            self.add(report)

    def add(self, report: SlackReport) -> None:
        # 폐쇄만 보관한다. 열림·모르겠음·기타는 기능 1 판정에 쓰지 않는다 (모르겠음은 보고로 인정하지 않음)
        if report.kind is ReportKind.CLOSED and report.room:
            self._closures[report.room].append(report.posted_at)

    def has_closure(self, room: str, start: datetime, end: datetime) -> bool:
        """start ≤ 게시 시각 ≤ end 인 폐쇄 보고가 있나 (양 끝 포함).

        재생 시험에서는 end에 "지금 시각"보다 늦은 값을 넣지 않아야 한다 (미래 보고를 미리 보는 것이 됨).
        이 제한은 부르는 쪽(RoomWatcher)이 지킨다.
        """
        return any(start <= t <= end for t in self._closures.get(room, []))

    def closures(self, room: str, start: datetime, end: datetime) -> list[datetime]:
        """start ≤ 게시 시각 ≤ end 인 폐쇄 보고 시각들 (양 끝 포함, 같은 "지금" 제한)."""
        return sorted(t for t in self._closures.get(room, []) if start <= t <= end)
