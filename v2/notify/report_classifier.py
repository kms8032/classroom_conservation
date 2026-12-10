"""
슬랙 폐쇄·열림 보고 분류 (기능정의서 기능 1 "슬랙 메시지 분류 규칙").

규칙 (위에서부터, 기능정의서 그대로):
    1. 세 자리 숫자를 모두 찾는다 ("호" 유무 무관, "304, 405호"처럼 여러 개도)
       - 감시하는 강의실(301, 304) → 처리
       - 알고 있지만 감시하지 않는 강의실(405 등) → 무시
       - 목록에 없는 번호(403 등) → 고치지 않고 "모르겠음"으로 기록
       - 번호가 없으면 → 기타 (공지 등)
    2. 상태: "열겠" → 폐쇄 / "닫" → 폐쇄 / "열었" → 열림 / 그 외 → 모르겠음
    3. 시각은 게시 시각. 본문의 시각("8시 20분")은 기록만 하고 판정에 쓰지 않는다

왜 "열겠"을 "닫"보다 먼저 보나
- "밥먹고 다시 열겠습니다"는 "닫"이 없지만 지금은 닫혀 있다는 뜻이다 (일시 폐쇄도 폐쇄, 기능정의서 용어 정의).

왜 추측해서 고치지 않나 (403 → 304?)
- "모르겠음"은 보고로 인정되지 않아 최악의 경우 잘못된 "확인 요망" 1건이다 (가벼운 피해).
- 잘못 고치면 다른 강의실의 진짜 누락을 놓칠 수 있다 (더 큰 피해).
"""

import json
import re
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from pathlib import Path

CONFIG_PATH = Path(__file__).resolve().parent.parent / "config" / "slack_rooms.json"

ROOM_NUMBER = re.compile(r"(?<!\d)\d{3}(?!\d)")          # 앞뒤가 숫자가 아닌 세 자리 (2026, 1234는 안 잡힘)
BODY_TIME = re.compile(r"\d{1,2}\s*시(?:\s*\d{1,2}\s*분)?")  # "8시 20분", "9시" — 기록용


class ReportKind(Enum):
    """보고 종류. 값은 화면·CSV에 그대로 보여줄 한국어 이름."""

    CLOSED = "폐쇄"
    OPENED = "열림"
    UNKNOWN = "모르겠음"   # 상태 단어가 없거나, 목록에 없는 강의실 번호
    OTHER = "기타"         # 강의실 번호가 없음 (공지 등)


@dataclass(frozen=True)
class SlackReport:
    """분류된 메시지 하나 (강의실이 여러 개면 강의실마다 하나씩)."""

    room: str | None          # 강의실 번호. 기타면 None
    kind: ReportKind
    posted_at: datetime       # 슬랙 게시 시각 — 판정에는 이것만 쓴다
    text: str
    body_times: tuple[str, ...] = field(default=())   # 본문에 적힌 시각 (기록만)


@dataclass(frozen=True)
class RoomLists:
    watched: frozenset[str]      # 처리하는 강의실
    ignored: frozenset[str]      # 알고 있지만 이 시스템 범위 밖인 강의실

    @classmethod
    def load(cls, path: Path = CONFIG_PATH) -> "RoomLists":
        raw = json.loads(path.read_text(encoding="utf-8"))
        return cls(frozenset(raw["watched"]), frozenset(raw["ignored"]))


def classify_state(text: str) -> ReportKind:
    """본문 → 폐쇄/열림/모르겠음. 순서가 규칙이다 (먼저 맞는 것)."""
    if "열겠" in text:
        return ReportKind.CLOSED
    if "닫" in text:
        return ReportKind.CLOSED
    if "열었" in text:
        return ReportKind.OPENED
    return ReportKind.UNKNOWN


def classify_message(text: str, posted_at: datetime, rooms: RoomLists) -> list[SlackReport]:
    """메시지 하나 → 강의실별 보고 목록. 무시할 강의실만 있으면 빈 목록."""
    body_times = tuple(m.group(0) for m in BODY_TIME.finditer(text))
    numbers = list(dict.fromkeys(ROOM_NUMBER.findall(text)))   # 순서 유지 + 중복 제거 ("304호 ... 304호")
    if not numbers:
        return [SlackReport(None, ReportKind.OTHER, posted_at, text, body_times)]

    state = classify_state(text)
    reports = []
    for number in numbers:
        if number in rooms.watched:
            reports.append(SlackReport(number, state, posted_at, text, body_times))
        elif number in rooms.ignored:
            continue
        else:
            # 목록에 없는 번호: 오타일 수 있지만 고치지 않는다 (모듈 설명 참고)
            reports.append(SlackReport(number, ReportKind.UNKNOWN, posted_at, text, body_times))
    return reports
