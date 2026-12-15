"""시간표 테스트 (presence/timetable.py). 실행: uv run python -m pytest tests/test_timetable.py"""

from datetime import date, datetime, timedelta

import pytest

from presence.timetable import Timetable

RAW = {
    "cleanup_minutes": 15,
    "weekly": {"tue": [["13:00", "16:00"], ["09:00", "12:00"]]},   # 순서가 섞여 있어도 정렬된다
    "dates": {"2026-12-08": [], "2026-12-12": [["10:00", "11:00"]]},   # 12-08(화) 휴강, 12-12(토) 보강
    "holidays": ["2026-12-15"],                                         # 화요일 공휴일
}
TT = Timetable(RAW)
TUE = date(2026, 12, 1)


def at(day: date, hhmm: str) -> datetime:
    return datetime.fromisoformat(f"{day} {hhmm}")


def test_weekly_slots_sorted_and_in_class_boundaries():
    assert [s.start.hour for s in TT.classes_on(TUE)] == [9, 13]
    assert TT.in_class(at(TUE, "09:00"))          # 시작 시각은 수업
    assert not TT.in_class(at(TUE, "12:00"))      # 끝 시각은 수업 아님
    assert not TT.in_class(at(TUE, "12:30"))      # 점심
    assert TT.in_class(at(TUE, "08:50"), margin=timedelta(minutes=10))


def test_dates_override_and_holiday():
    assert TT.classes_on(date(2026, 12, 8)) == []                 # 휴강
    assert TT.in_class(at(date(2026, 12, 12), "10:30"))           # 토요일 보강
    assert TT.classes_on(date(2026, 12, 15)) == []                # 공휴일
    assert TT.classes_on(date(2026, 12, 2)) == []                 # 수요일: 시간표에 없음


def test_monitoring_window():
    assert TT.monitoring_starts_at(TUE) == at(TUE, "16:15")       # 마지막 수업 16:00 + 정리 15분
    assert not TT.is_monitoring(at(TUE, "16:10"))
    assert TT.is_monitoring(at(TUE, "16:15"))
    assert TT.is_monitoring(at(date(2026, 12, 2), "10:00"))       # 수업 없는 날은 하루 전체


@pytest.mark.parametrize("raw", [
    {"weekly": {"monday": []}},                                   # 요일 이름 틀림
    {"weekly": {"mon": [["12:00", "09:00"]]}},                    # 끝이 시작보다 빠름
])
def test_bad_config_raises(raw):
    with pytest.raises(ValueError):
        Timetable(raw)


def test_term_and_uncertain():
    tt = Timetable({**RAW, "term": ["2026-08-24", "2026-12-11"], "uncertain": [["2026-11-30", "2026-12-05"]]})
    assert tt.classes_on(TUE)                                     # 학기 안 화요일
    assert tt.classes_on(date(2026, 12, 22)) == []                # 학기 밖 화요일 (방학)
    assert tt.classes_on(date(2026, 12, 12))                      # 학기 밖(12-12)이어도 dates가 먼저
    assert tt.is_uncertain(TUE) and tt.is_uncertain(date(2026, 12, 5))
    assert not tt.is_uncertain(date(2026, 11, 24))


@pytest.mark.parametrize("room", ["301", "304"])
def test_real_configs_load(room):
    from presence.timetable import load_timetable
    tt = load_timetable(room)
    assert tt.term is not None
    assert any(tt.classes_on(date(2026, 10, 13 + i)) for i in range(5))   # 평일 어딘가에 수업이 있다


def test_exam_week_overrides_weekly():
    from presence.timetable import load_timetable
    tt = load_timetable("301")
    assert tt.classes_on(date(2026, 12, 8)) == []                 # 화요일이지만 301호 시험 없음
    assert tt.in_class(at(date(2026, 12, 7), "13:30"))            # 월 5·6교시 AIAgent 시험
    assert not tt.in_class(at(date(2026, 12, 7), "16:30"))        # 월요일 평소 수업(16:00~)은 없음
    assert tt.is_exam(date(2026, 12, 7)) and tt.is_exam(date(2026, 12, 12))
    assert not tt.is_exam(date(2026, 12, 5)) and not tt.is_exam(date(2026, 12, 13))


def test_real_301_exceptions():
    """공식 휴보강 일정·K-move 시간표에서 옮긴 날짜별 예외 (2026-2학기)."""
    from presence.timetable import load_timetable
    tt = load_timetable("301")
    assert tt.classes_on(date(2026, 12, 1)) == tt.classes_on(date(2026, 11, 26))   # 보강 주간 12-01(화) ← 목요일 시간표
    assert tt.classes_on(date(2026, 10, 29)) == []                                  # 휴강 (종합작품전)
    assert tt.classes_on(date(2026, 11, 5)) == []                                   # 취업캠프
    assert tt.in_class(at(date(2026, 11, 23), "14:30"))                             # K-move 표: AI Agent 구축 및 활용
    assert tt.in_class(at(date(2026, 11, 20), "09:30"))                             # 금요일 K-move 1·2교시
    assert not tt.is_uncertain(date(2026, 12, 1))
