"""
기능 8: 다음 날 이용 요약 (템플릿).

입력은 SQLite에 쌓인 알림·판정 기록뿐이다 (영상·사진은 보지 않음, 기능정의서 기능 8 ②).
이 파일은 DB를 모른다: 기록을 객체로 받아 요약을 만들고 글로 바꾼다 → pytest로 시험할 수 있다.
DB에서 읽는 일은 scripts/daily_summary.py가 한다.

왜 템플릿인가 (기능정의서 기능 8 ③, 진행 원칙 2번 "규칙 먼저")
- 목표가 "사실과 다른 내용 0건"이다. 모든 문장이 기록 한 줄(또는 몇 줄의 개수·시각)에서 바로 나오게 하면
  틀릴 수 있는 곳이 "기록 자체가 틀린 경우"뿐이다. LLM 문장화는 이 템플릿으로 읽기 어려울 때만 검토한다.
- 기록에 없는 것은 쓰지 않는다 (이용 목적, 이용자, 문이 잠겼는지).

기간: D일 08:30 ~ 다음 날 08:30
- 평일 08:30에 조교가 문을 연다 (기능정의서 현장 운영 방식). 개방부터 다음 개방까지를 하루로 보면
  "전날 감시 시간 전체"(수업 후 저녁 ~ 새벽)가 한 요약에 끊기지 않고 들어간다.

기록이 없는 구간을 꼭 적는 이유
- "수업 외 이용 없음"은 기록이 있을 때만 사실이다. 그림자 운영이 멈췄던 시간(12-12~13 주말 등)에는
  이용이 있어도 알 수 없으므로, 이용·알림이 없다는 문장 옆에 기록 공백을 함께 적는다.
"""

from dataclasses import dataclass, field
from datetime import date, datetime, time, timedelta

from presence.alerts import AlertKind, duration_text, hm

DAY_START = time(8, 30)                 # 요약 하루의 시작 (아침 개방)
RECORD_GAP = timedelta(minutes=2)       # 판정 간격(10초)에서 이보다 길게 끊기면 "기록 없음" (shadow_replay의 LIVE_GAP과 같은 값)
RESTART_WINDOW = timedelta(minutes=2)   # 실행 시작 뒤 이 안에 나온 "이용 중"은 재시작 때 확인한 것으로 본다 (12-15 전 기록용)
WEEKDAYS = "월화수목금토일"


# ──────────────────────────────────────────────
# 입력
# ──────────────────────────────────────────────
@dataclass(frozen=True)
class AlertRecord:
    """alerts 표 한 줄. details의 시각은 이미 datetime으로 바꿔 둔다."""

    at: datetime
    kind: AlertKind
    message: str
    details: dict
    run_started: datetime | None = None   # 이 알림을 낸 실행(run)이 시작된 시각

    @property
    def notify(self) -> bool:
        """슬랙 대상이었나. 12-15 전 기록에는 표시가 없다 → 그때는 상한이 없었으므로 대상으로 본다."""
        return self.details.get("notify", True)


@dataclass(frozen=True)
class Period:
    start: datetime
    end: datetime

    @classmethod
    def of_day(cls, day: date) -> "Period":
        start = datetime.combine(day, DAY_START)
        return cls(start, start + timedelta(days=1))


def find_gaps(times: list[datetime], period: Period, until: datetime) -> list[tuple[datetime, datetime]]:
    """판정 기록 시각 목록에서 기록이 없는 구간. until(요약을 만든 시각)보다 뒤는 아직 안 온 시간이라 빼지 않는다."""
    end = min(period.end, until)
    gaps, prev = [], period.start
    for t in sorted(times):
        if t - prev > RECORD_GAP:
            gaps.append((prev, t))
        prev = max(prev, t)
    if end - prev > RECORD_GAP:
        gaps.append((prev, end))
    return gaps


# ──────────────────────────────────────────────
# 요약 (계산)
# ──────────────────────────────────────────────
@dataclass
class Usage:
    start: datetime
    end: datetime | None             # None = 이 기간 안에 종료 기록이 없음
    reported: bool | None            # 폐쇄 보고 (종료 기록이 없으면 None)
    from_watch_start: bool           # 감시 시작(수업 종료) 때 이미 사람이 있었음
    restarted: bool = False          # 시스템 재시작 때 이미 있었음 → 시작 시각을 모름 (start = 재시작 뒤 확인 시각)


@dataclass
class LightIncident:
    """퇴실 한 번(점검 하나)에 묶인 조명 알림들."""

    first: datetime
    last: datetime
    notified: int                    # 슬랙 대상 (상한 5번 안)
    recorded_only: int               # 상한을 넘어 기록만
    reported: bool                   # 첫 알림이 "폐쇄 보고 있음"(조명 켜짐)이었나


@dataclass
class RoomSummary:
    room: str
    period: Period
    usages: list[Usage] = field(default_factory=list)
    report_checks: list[AlertRecord] = field(default_factory=list)     # 문단속·보고 확인 요망 (슬랙)
    staff_locks: list[AlertRecord] = field(default_factory=list)       # 조교 잠금 (기록만)
    lights: list[LightIncident] = field(default_factory=list)
    late_reports: list[AlertRecord] = field(default_factory=list)
    occupied_after_report: list[AlertRecord] = field(default_factory=list)
    all_camera_down: list[AlertRecord] = field(default_factory=list)
    camera_down: dict[str, int] = field(default_factory=dict)          # 카메라별 끊김 알림 수
    gaps: list[tuple[datetime, datetime]] = field(default_factory=list)
    has_records: bool = True


def summarize_room(room: str, period: Period, alerts: list[AlertRecord], record_times: list[datetime],
                   until: datetime) -> RoomSummary:
    """한 강의실의 하루 요약. alerts·record_times는 이미 period 안의 것만 받는다."""
    s = RoomSummary(room, period, has_records=bool(record_times))
    s.gaps = find_gaps(record_times, period, until)
    alerts = sorted(alerts, key=lambda a: a.at)

    s.usages = _usages(alerts)
    for a in alerts:
        if a.kind is AlertKind.REPORT_CHECK:
            (s.report_checks if a.notify else s.staff_locks).append(a)
        elif a.kind is AlertKind.REPORT_LATE:
            s.late_reports.append(a)
        elif a.kind is AlertKind.REPORT_BUT_OCCUPIED:
            s.occupied_after_report.append(a)
        elif a.kind is AlertKind.CAMERA_ALL_DOWN:
            s.all_camera_down.append(a)
        elif a.kind is AlertKind.CAMERA_DOWN:
            camera = a.details.get("camera", "?")
            s.camera_down[camera] = s.camera_down.get(camera, 0) + 1
    s.lights = _light_incidents(alerts)
    return s


def _usages(alerts: list[AlertRecord]) -> list[Usage]:
    """이용 종료 기록을 기준으로 이용 구간을 만든다. 시작만 있고 종료가 없는 것은 끝에 따로 붙인다.

    종료 기록(details의 start·end·reported)을 기준으로 삼는 이유: 판정 코드가 이용 한 번을 닫으며 남긴 값이라
    시작 알림과 짝을 맞추는 추측이 필요 없다. 재시작하면 "이용 중"이 다시 나오는데(같은 이용), 종료 기록은 하나뿐이다.
    """
    usages: list[Usage] = []
    opened: Usage | None = None   # 아직 종료 기록이 없는 시작 (가장 이른 것)
    for a in alerts:
        if a.kind in (AlertKind.USAGE_START, AlertKind.USAGE_ONGOING):
            if opened is not None:
                continue   # 재시작으로 같은 이용의 "이용 중"이 또 나옴 → 처음 것을 둔다
            if a.kind is AlertKind.USAGE_START:
                opened = Usage(a.details.get("first_seen") or a.at, None, None, False)
            elif _restart_ongoing(a):
                # 재시작 때 이미 있음: details의 start는 감시 시작을 거슬러 찾은 값이라 실제 시작이 아니다
                # (12-15 19:31 304호: "12-14 19:31부터"로 남음) → 시작은 모른다고 쓴다
                opened = Usage(a.at, None, None, True, restarted=True)
            else:
                opened = Usage(a.details.get("start") or a.at, None, None, True)
        elif a.kind is AlertKind.USAGE_END:
            reported = a.details.get("reported")
            if reported is None:                      # 12-15 전 기록: 문장에만 있다
                reported = "폐쇄 보고 있음" in a.message
            restarted = a.details.get("restarted")
            if restarted is None:                     # 12-15 전 기록: 앞의 "이용 중"으로 판단
                restarted = opened is not None and opened.restarted
            start = opened.start if restarted and opened is not None else a.details["start"]
            usages.append(Usage(start, a.details["end"], reported, bool(a.details.get("from_watch_start")), restarted))
            opened = None
    if opened is not None:
        usages.append(opened)
    return usages


def _restart_ongoing(a: AlertRecord) -> bool:
    """재시작 때 확인한 "이용 중"인가.

    12-15부터는 details에 restarted가 있다. 그 전 기록에는 없어서, 실행이 시작된 지 2분 안에 나온 "이용 중"을
    재시작으로 본다 (12-10 301호: 재시작마다 "이용 중"이 나오고 start가 재시작 시각이라 "20:44부터 5분"으로 틀리게 나왔다).
    정상 감시 시작을 재시작으로 잘못 봐도 "시작 모름"으로 쓸 뿐 틀린 시각을 쓰지는 않는다.
    """
    if "restarted" in a.details:
        return bool(a.details["restarted"])
    return a.run_started is not None and a.at - a.run_started <= RESTART_WINDOW


def _light_incidents(alerts: list[AlertRecord]) -> list[LightIncident]:
    """조명 알림을 점검(퇴실 확정 시각)별로 묶는다. 같은 퇴실의 첫 알림과 반복이 한 사건이다."""
    groups: dict[object, list[AlertRecord]] = {}
    for a in alerts:
        if a.kind in (AlertKind.LIGHT_ON, AlertKind.LIGHT_ON_10MIN, AlertKind.LIGHT_REPEAT):
            groups.setdefault(a.details.get("confirmed_at"), []).append(a)
    incidents = []
    for items in groups.values():
        items.sort(key=lambda a: a.at)
        incidents.append(LightIncident(
            first=items[0].at, last=items[-1].at,
            notified=sum(a.notify for a in items), recorded_only=sum(not a.notify for a in items),
            reported=items[0].kind is AlertKind.LIGHT_ON))
    return sorted(incidents, key=lambda i: i.first)


# ──────────────────────────────────────────────
# 글 (출력)
# ──────────────────────────────────────────────
def day_text(t: datetime) -> str:
    return f"{t:%m-%d}({WEEKDAYS[t.weekday()]})"


def at_text(t: datetime, period: Period) -> str:
    """기간 시작 날짜면 시:분만, 다음 날이면 '다음 날'을 붙인다 (새벽 시각을 전날로 읽지 않게)."""
    return hm(t) if t.date() == period.start.date() else f"{day_text(t)} {hm(t)}"


def render_room(s: RoomSummary, shadow: bool = False) -> list[str]:
    p = s.period
    lines = [f"*{s.room}호*"]
    if not s.has_records:
        return lines + ["  기록 없음 (그림자 운영이 이 기간에 돌지 않았음) → 이용·알림을 알 수 없음"]

    # 수업 외 이용
    if s.usages:
        lines.append(f"  수업 외 이용 {len(s.usages)}회")
        for u in s.usages:
            if u.restarted:
                begin = f"시작 모름 (시스템 재시작 {at_text(u.start, p)} 때 이미 있음)"
            else:
                begin = at_text(u.start, p) + (" (수업 종료 때 이미 있음)" if u.from_watch_start else "")
            if u.end is None:
                lines.append(f"  · {begin} ~ 이 기간 안에 종료 기록 없음")   # 다음 기간에 종료가 있을 수 있다
            else:
                # 그림자 운영은 슬랙 보고를 읽지 않는다 → 기록의 "보고 없음"은 사실이 아니다 (12-10 301호 20:50 보고가 있었음)
                report = "폐쇄 보고 확인 안 함" if shadow else ("폐쇄 보고 있음" if u.reported else "폐쇄 보고 없음")
                took = "" if u.restarted else f" ({duration_text(u.end - u.start)})"   # 시작을 모르면 길이도 모른다
                lines.append(f"  · {begin} ~ {at_text(u.end, p)}{took}, {report}")
    else:
        lines.append("  수업 외 이용 기록 없음" + (" (아래 기록 없는 구간 제외)" if s.gaps else ""))

    # 문단속·조명
    for a in s.report_checks:
        lines.append(f"  · 문단속·보고 확인 요망 {at_text(a.at, p)} ({_empty_since(a, p)})")
    if s.staff_locks:
        times = ", ".join(at_text(a.at, p) for a in s.staff_locks)
        lines.append(f"  · 아무도 쓰지 않음, 17시 전 조교 잠금으로 봄 (기록만) {times}")
    for i in s.lights:
        kind = "폐쇄 보고 뒤 조명 켜짐" if i.reported else "빈 강의실 조명 켜짐"
        count = f"알림 {i.notified}회" + (f" + 기록만 {i.recorded_only}회" if i.recorded_only else "")
        span = at_text(i.first, p) if i.first == i.last else f"{at_text(i.first, p)} ~ {at_text(i.last, p)}"
        lines.append(f"  · {kind} {span} ({count})")
    for a in s.late_reports:
        lines.append(f"  · 늦은 폐쇄 보고 {at_text(a.at, p)}")
    for a in s.occupied_after_report:
        lines.append(f"  · 폐쇄 보고 뒤 사람 검출 {at_text(a.at, p)}")
    if not (s.report_checks or s.lights or s.late_reports or s.occupied_after_report):
        lines.append("  문단속·조명 알림 없음")

    # 판정을 믿을 수 있는 범위
    for a in s.all_camera_down:
        since = a.details.get("since") or a.at
        lines.append(f"  · 카메라 전체 끊김 {at_text(since, p)}부터 (그동안 판정 중단)")
    if s.camera_down:
        lines.append("  · 카메라 끊김 알림: " + ", ".join(f"{c} {n}회" for c, n in sorted(s.camera_down.items())))
    if s.gaps:
        total = sum((b - a for a, b in s.gaps), timedelta())
        spans = ", ".join(f"{at_text(a, p)}~{at_text(b, p)}" for a, b in s.gaps[:5])
        more = f" 외 {len(s.gaps) - 5}구간" if len(s.gaps) > 5 else ""
        lines.append(f"  · 기록 없는 구간 {duration_text(total)}: {spans}{more}")
    return lines


def _empty_since(a: AlertRecord, p: Period) -> str:
    last_seen = a.details.get("last_seen")
    return f"마지막 검출 {at_text(last_seen, p)}" if last_seen else "감시 시작부터 비어 있음"


def render(summaries: list[RoomSummary], made_at: datetime, shadow: bool) -> str:
    p = summaries[0].period
    head = f"[강의실 이용 요약] {day_text(p.start)} {hm(p.start)} ~ {day_text(p.end)} {hm(p.end)}"
    if made_at < p.end:
        head += f" (요약 시각 {day_text(made_at)} {hm(made_at)}까지)"
    lines = [head]
    if shadow:
        lines.append("그림자 운영 기록: 알림은 보내지 않았고 슬랙 보고도 읽지 않았음. '알림 n회'는 운영이었다면 슬랙에 갔을 횟수,"
                     " '확인 요망'은 보고 여부를 모른 채 나온 것 (보고가 있었을 수 있음)")
    for s in summaries:
        lines += [""] + render_room(s, shadow)
    return "\n".join(lines)
