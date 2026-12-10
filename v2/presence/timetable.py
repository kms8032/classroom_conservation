"""
강의실 시간표 (config/timetable_<room>.json).

쓰는 곳
- 기능 1·3: 감시 시간 = 그날 마지막 수업 종료 + 정리 시간 이후, 수업 없는 날은 하루 전체
- 기능 7: "시간표상 수업 시간 + 사람 있음 → 수업" 규칙 (VLM보다 먼저 잰다, 진행 원칙 2번)

JSON 모양
{
  "cleanup_minutes": 15,
  "weekly": {"mon": [["09:00", "12:00"], ["13:00", "16:00"]], "tue": [], ...},
  "dates": {"2026-11-20": [], "2026-11-27": [["18:00", "20:00"]]},   # 그날만 바꿈 (휴강 = 빈 목록, 보강 = 그날 수업 전체)
  "holidays": ["2026-12-25"],
  "term": ["2026-08-24", "2026-12-12"],                # 학기 기간. 밖(방학)은 수업 없음
  "uncertain": [["2026-11-30", "2026-12-05"]],         # 시간표대로 했는지 모르는 기간 (보강 주간)
  "exams": [["2026-12-07", "2026-12-12"]]              # 시험 기간. 시험 시각은 "dates"에 적는다
}
"_"로 시작하는 키는 사람이 읽는 메모라 무시한다.

왜 uncertain을 따로 두나
- 보강 주간은 시간표와 다르게 썼을 수 있지만 어떻게 바뀌었는지 모른다. "dates"로 적을 수 없으니
  수업 목록은 요일 시간표를 그대로 쓰되, 평가에서는 이 날들을 따로 보고해 숫자가 섞이지 않게 한다.

왜 exams를 따로 두나
- 기능 1·3에는 시험도 강의실을 쓰는 시간이라 "dates"에 넣는다.
- 기능 7(지금 강의 중인가)에서는 시험이 강의도 자습도 아니고 사진으로 자습과 구분하기 어려워 평가에서 뺀다 (2026-12-10 결정).

왜 "dates"가 그날 수업 전체를 덮어쓰나
- 보강·휴강을 "더하기/빼기"로 적으면 한 날짜를 이해하려고 두 곳을 봐야 한다. 그날 실제 수업을 통째로 적는 편이 틀리기 어렵다.

모든 판단은 시각(now)을 인자로 받는다 (CLAUDE.md: 스냅샷 재생과 pytest를 위해 실제 시계를 읽지 않는다).
"""

import json
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from pathlib import Path

CONFIG_DIR = Path(__file__).resolve().parent.parent / "config"
WEEKDAYS = ("mon", "tue", "wed", "thu", "fri", "sat", "sun")   # date.weekday() 순서


@dataclass(frozen=True)
class ClassSlot:
    start: time
    end: time

    def contains(self, at: time, margin: timedelta = timedelta(0)) -> bool:
        """수업 시간 안인가. margin만큼 앞뒤로 넓혀 본다 (일찍 시작·늦게 끝나는 수업)."""
        day = date(2000, 1, 1)   # 시각끼리 더하고 빼려고 아무 날짜에 붙인다
        start = datetime.combine(day, self.start) - margin
        end = datetime.combine(day, self.end) + margin
        return start <= datetime.combine(day, at) < end


def parse_slots(raw: list) -> list[ClassSlot]:
    slots = [ClassSlot(time.fromisoformat(s), time.fromisoformat(e)) for s, e in raw]
    for slot in slots:
        if slot.end <= slot.start:
            raise ValueError(f"수업 끝이 시작보다 빠릅니다: {slot}")
    return sorted(slots, key=lambda s: s.start)


class Timetable:
    def __init__(self, raw: dict):
        unknown = set(raw.get("weekly", {})) - set(WEEKDAYS)
        if unknown:
            raise ValueError(f"요일 이름은 {WEEKDAYS} 중 하나: {sorted(unknown)}")
        self.cleanup = timedelta(minutes=int(raw.get("cleanup_minutes", 15)))
        self.weekly = {d: parse_slots(raw.get("weekly", {}).get(d, [])) for d in WEEKDAYS}
        self.dates = {date.fromisoformat(d): parse_slots(s) for d, s in raw.get("dates", {}).items()}
        self.holidays = {date.fromisoformat(d) for d in raw.get("holidays", [])}
        term = raw.get("term")
        self.term = (date.fromisoformat(term[0]), date.fromisoformat(term[1])) if term else None
        self.exams = [(date.fromisoformat(a), date.fromisoformat(b)) for a, b in raw.get("exams", [])]
        self.uncertain = [(date.fromisoformat(a), date.fromisoformat(b)) for a, b in raw.get("uncertain", [])]

    def classes_on(self, day: date) -> list[ClassSlot]:
        """그날 수업 목록. 순서: 그날만 바꾼 값 → 학기 밖·공휴일(없음) → 요일 시간표."""
        if day in self.dates:
            return self.dates[day]
        if self.term and not (self.term[0] <= day <= self.term[1]):
            return []
        if day in self.holidays:
            return []
        return self.weekly[WEEKDAYS[day.weekday()]]

    def is_uncertain(self, day: date) -> bool:
        """시간표대로 강의실을 썼는지 모르는 날인가 (보강 주간 등). 평가에서 따로 보고하는 데 쓴다."""
        return any(a <= day <= b for a, b in self.uncertain)

    def is_exam(self, day: date) -> bool:
        """시험 기간인가. 기능 7 평가에서 빼는 데 쓴다."""
        return any(a <= day <= b for a, b in self.exams)

    def in_class(self, now: datetime, margin: timedelta = timedelta(0)) -> bool:
        return any(slot.contains(now.time(), margin) for slot in self.classes_on(now.date()))

    def monitoring_starts_at(self, day: date) -> datetime:
        """감시 시간 시작: 마지막 수업 종료 + 정리 시간. 수업 없는 날은 그날 0시."""
        slots = self.classes_on(day)
        if not slots:
            return datetime.combine(day, time(0))
        return datetime.combine(day, max(s.end for s in slots)) + self.cleanup

    def is_monitoring(self, now: datetime) -> bool:
        """기능 1·3의 감시 시간인가. 첫 수업 전 아침(08:30 개방 ~ 첫 수업)은 감시하지 않는다 (기능정의서: 마지막 수업 이후만)."""
        return now >= self.monitoring_starts_at(now.date())


def load_timetable(room: str) -> Timetable:
    with open(CONFIG_DIR / f"timetable_{room}.json", encoding="utf-8") as f:
        return Timetable(json.load(f))
