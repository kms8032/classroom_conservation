"""
슬랙 보고 분류 규칙 테스트 (기능정의서 기능 1 "슬랙 메시지 분류 규칙", 브랜치 프롬프트의 테스트 문장).

실행 (v2 폴더에서):
    uv run python -m pytest tests/test_report_classifier.py
"""

from datetime import datetime, timedelta

import pytest

from notify import ReportKind, ReportLog, RoomLists, SlackReport, classify_message

T = datetime(2026, 12, 1, 22, 49)
ROOMS = RoomLists(watched=frozenset({"301", "304"}), ignored=frozenset({"405"}))


def kinds(text: str) -> list[tuple[str | None, ReportKind]]:
    return [(r.room, r.kind) for r in classify_message(text, T, ROOMS)]


@pytest.mark.parametrize("text, expected", [
    ("301호 문 닫았습니다", [("301", ReportKind.CLOSED)]),
    ("304 문 열었습니다", [("304", ReportKind.OPENED)]),                    # "호" 없어도 번호로 본다
    ("301호 밥먹고 다시 열겠습니다", [("301", ReportKind.CLOSED)]),           # "닫" 없는 일시 폐쇄
    ("301호 닫았습니다 저녁 먹고 다시 열겠습니다", [("301", ReportKind.CLOSED)]),
    ("304, 405호 닫았습니다", [("304", ReportKind.CLOSED)]),                # 405는 범위 밖이라 무시
    ("304호 닫았습니댜", [("304", ReportKind.CLOSED)]),                      # 오타여도 "닫"이 있음
    ("403호?", [("403", ReportKind.UNKNOWN)]),                              # 목록에 없는 번호는 고치지 않는다
    ("403호 닫았습니다", [("403", ReportKind.UNKNOWN)]),                     # 304의 오타일 수 있지만 추측 안 함
    ("301호 확인했습니다", [("301", ReportKind.UNKNOWN)]),                   # 상태 단어 없음
    ("오늘 대청소 있습니다", [(None, ReportKind.OTHER)]),                      # 번호 없음 = 기타
    ("405호 닫았습니다", []),                                                # 범위 밖만 있으면 아무것도 없음
    ("301호 304호 닫았습니다", [("301", ReportKind.CLOSED), ("304", ReportKind.CLOSED)]),
    ("301호 닫았습니다 (301호)", [("301", ReportKind.CLOSED)]),               # 같은 번호 두 번은 하나
    ("2026년 301호 닫았습니다", [("301", ReportKind.CLOSED)]),                # 네 자리 숫자는 번호가 아님
])
def test_classify(text, expected):
    assert kinds(text) == expected


def test_body_time_is_recorded_but_posted_at_is_used():
    """'8시 20분에 닫았습니다'를 22:49에 올려도 판정 시각은 게시 시각이다."""
    [report] = classify_message("304호 8시 20분에 문 닫았습니다", T, ROOMS)
    assert report.kind is ReportKind.CLOSED
    assert report.posted_at == T
    assert report.body_times == ("8시 20분",)


def test_room_lists_load_from_config():
    rooms = RoomLists.load()
    assert {"301", "304"} <= rooms.watched
    assert not rooms.watched & rooms.ignored


# ──────────────────────────────────────────────
# ReportLog
# ──────────────────────────────────────────────
def test_report_log_keeps_only_closures_with_inclusive_bounds():
    log = ReportLog([
        SlackReport("301", ReportKind.CLOSED, T, ""),
        SlackReport("301", ReportKind.OPENED, T + timedelta(minutes=30), ""),
        SlackReport("403", ReportKind.UNKNOWN, T, ""),
    ])
    assert log.has_closure("301", T, T)                       # 양 끝 포함
    assert not log.has_closure("301", T + timedelta(seconds=1), T + timedelta(hours=1))   # 열림은 폐쇄가 아님
    assert not log.has_closure("304", T, T)
