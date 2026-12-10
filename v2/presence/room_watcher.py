"""
기능 1(전원 퇴실 → 미보고·문단속 확인, B안)과 기능 3(수업 외 이용)의 상태 기계. 강의실 하나에 하나.

매 판정(묶음 하나)마다 update(관측, 조명 상태)를 부르면 그때 낼 알림 목록을 돌려준다.

    관측 ──→ PresenceTracker ──→ 입실(Entered) / 퇴실(Exited)
                                     │
    감시 시간인가? (watch_window) ───┤ 감시 밖이면 상태만 따라가고 알림 없음
                                     ▼
              입실 → "이용 시작" (점검 중이었으면 점검 끝)
              퇴실 → ExitCheck 시작 (조명 × 폐쇄 보고, 아래 표)
    감시 시작 순간: 사람 있음 → "이용 중" / 비어 있음 → ExitCheck(수업 후 아무도 안 씀)

ExitCheck 판정 표 (기능정의서 기능 1 판정 흐름 2):
    | 조명 | 폐쇄 보고(인정 범위 안) | 알림 |
    | 꺼짐 | 있음 | 없음 (정상 종료) |
    | 꺼짐 | 없음 | 인정 범위가 끝날 때(확정 후 3분)까지 없으면 "문단속·보고 확인 요망" |
    | 켜짐 | 없음 | 확정 후 10분째 켜져 있으면 "비어 있음, 조명 10분째 켜짐" |
    | 켜짐 | 있음 | 즉시 "조명 켜짐" |
    조명 알림 뒤에는 사람이 검출될 때까지 5분 간격으로 반복한다.

보고 인정 범위: 마지막 검출 10분 전 ~ 확정 후 3분. 수업 후 아무도 쓰지 않은 강의실은 감시 시작 ~ 시작 후 3분.
- 시작점을 마지막 검출보다 앞에 두는 이유: 학생이 아직 카메라에 잡힌 채 문 앞에서 보고를 올릴 수 있다.
- 범위보다 오래된 보고는 인정하지 않는다 (보고한 뒤 다시 사람이 머문 경우).
- "지금"보다 늦은 보고는 보지 않는다: 재생 시험에서 미래 보고를 미리 보면 실제 운영보다 좋게 나온다.

조명 "알 수 없음"(판정용·예비 카메라 모두 빠짐)일 때: 조명 알림은 내지 않고, 보고 확인은 꺼짐과 같이 한다.
조명을 모른다고 보고 누락 확인까지 미루면 B안의 목적(누락 잡기)을 놓치기 때문이다.
"""

from dataclasses import dataclass, field
from datetime import datetime, timedelta

from light.light_status import LightStatus
from notify.report_log import ReportLog
from presence.alerts import Alert, AlertKind, duration_text, hm
from presence.presence_tracker import Entered, Exited, Observation, Occupancy, PresenceTracker
from presence.watch_window import Schedule, is_watching


@dataclass(frozen=True)
class WatchSettings:
    """바꿔 볼 만한 값을 한곳에. 기본값은 기능정의서 초기값."""

    exit_after: timedelta = timedelta(minutes=3)        # 3분 미검출 → 퇴실 확정
    enter_count: int = 2                                # 연속 검출 수 → 입실 확정
    report_before: timedelta = timedelta(minutes=10)    # 보고 인정 시작: 마지막 검출 10분 전 (미정, 실측 후 조정)
    report_after: timedelta = timedelta(minutes=3)      # 보고 인정 끝: 확정 후 3분
    light_wait: timedelta = timedelta(minutes=10)       # 켜짐 + 보고 없음 → 10분째 알림
    light_repeat: timedelta = timedelta(minutes=5)      # 조명 반복 간격


@dataclass
class UsageSession:
    """기능 3의 이용 한 번."""

    start: datetime
    from_watch_start: bool          # 감시 시작 때 이미 사람이 있었음 ("수업 종료 기준")
    end: datetime | None = None     # 마지막 검출 시각


@dataclass
class ExitCheck:
    """퇴실 확정(또는 감시 시작 때 비어 있음) 뒤의 점검 하나. 사람이 다시 검출되면 끝난다."""

    confirmed_at: datetime
    last_seen: datetime | None      # None = 수업 후 아무도 쓰지 않은 강의실
    window_start: datetime
    window_end: datetime
    session: UsageSession | None    # 이 점검으로 끝난 이용 (이용 종료 알림에 씀)
    report_alert_sent: bool = False
    usage_end_sent: bool = False
    light_alert_at: datetime | None = None   # 마지막 조명 알림 시각 (반복 계산)
    sent: list[AlertKind] = field(default_factory=list)


class RoomWatcher:
    def __init__(self, room: str, schedule: Schedule, reports: ReportLog,
                 settings: WatchSettings = WatchSettings()):
        self.room = room
        self.schedule = schedule
        self.reports = reports
        self.settings = settings
        self.presence = PresenceTracker(settings.exit_after, settings.enter_count)
        self.watching = False
        self.session: UsageSession | None = None
        self.check: ExitCheck | None = None
        self.checks: list[ExitCheck] = []   # 만든 점검 전부 (재생 시험에서 "어느 점검이 어느 보고를 받았나"를 보려고)
        self._watch_started_at: datetime | None = None
        self._start_pending = False   # 감시가 시작됐는데 재실 상태를 아직 모름 (재시작 직후)

    # ──────────────────────────────────────────────
    def update(self, obs: Observation, light: LightStatus) -> list[Alert]:
        now = obs.at
        event = self.presence.update(obs)   # 감시 밖에서도 재실 상태는 계속 따라간다
        watching = is_watching(self.schedule, now)

        if not watching:
            if self.watching:
                self._end_watch()
            return []

        alerts: list[Alert] = []
        if not self.watching:
            self.watching = True
            self._watch_started_at = now
            self._start_pending = True
            if isinstance(event, Exited) and event.last_seen is not None:
                # 감시 시작 바로 그 순간에 퇴실이 확정됨: "아무도 안 씀"이 아니라 보통 퇴실로 점검한다
                # (보고 인정 범위를 마지막 검출 기준으로 잡아야 정리하며 올린 보고를 인정한다)
                self._start_pending = False
            else:
                event = None   # 감시 시작 순간은 아래 _on_watch_start가 상태로 판단한다 (이벤트를 두 번 쓰지 않게)

        if self._start_pending:
            alerts += self._on_watch_start(now)
        elif isinstance(event, Entered):
            alerts += self._on_entered(event, now)
        elif isinstance(event, Exited):
            self._on_exited(event)

        if self.check is not None:
            alerts += self._evaluate_check(now, light)
        return alerts

    # ──────────────────────────────────────────────
    def _end_watch(self) -> None:
        """감시 시간이 끝남 (아침 개방, 또는 수업이 있는 날로 넘어감). 진행 중이던 이용·점검은 알림 없이 닫는다."""
        self.watching = False
        self.session = None
        self.check = None
        self._start_pending = False

    def _on_watch_start(self, now: datetime) -> list[Alert]:
        status = self.presence.status
        if status is Occupancy.UNKNOWN:
            return []   # 재실 상태가 정해질 때까지 기다린다 (_start_pending 유지)
        self._start_pending = False
        if status is Occupancy.OCCUPIED:
            # 감시 시작 때 이미 사람이 있으면 그 시각을 이용 시작으로 본다 (기능 3 ③)
            self.session = UsageSession(start=self._watch_started_at, from_watch_start=True)
            return [Alert(AlertKind.USAGE_ONGOING, self.room, now,
                          f"{self.room}호 이용 중, 수업 종료 기준 {hm(self._watch_started_at)}",
                          {"start": self._watch_started_at})]
        # 비어 있음: 수업 후 아무도 쓰지 않은 강의실 → 감시 시작 ~ 시작 후 3분 안의 보고를 본다
        start = self._watch_started_at
        self._start_check(ExitCheck(confirmed_at=now, last_seen=None, window_start=start,
                                    window_end=max(now, start) + self.settings.report_after, session=None))
        return []

    def _on_entered(self, event: Entered, now: datetime) -> list[Alert]:
        alerts: list[Alert] = []
        if self.check is not None:
            # 아직 "이용 종료"를 못 냈으면(보고 인정 범위 안에 다시 들어옴) 지금까지의 보고로 낸다
            alerts += self._usage_end(self.check, now, force=True)
            self.check = None   # 사람이 검출됐으니 점검·조명 반복을 끝낸다
        self.session = UsageSession(start=event.first_seen, from_watch_start=False)
        alerts.append(Alert(AlertKind.USAGE_START, self.room, now,
                            f"{self.room}호 수업 외 이용 시작 {hm(event.first_seen)}",
                            {"first_seen": event.first_seen}))
        return alerts

    def _on_exited(self, event: Exited) -> None:
        s = self.settings
        session = self.session
        if session is not None:
            session.end = event.last_seen
        self.session = None
        if event.last_seen is None:
            # 알 수 없음 → 비어 있음 (재시작 뒤 감시 중에 처음 확정): 본 사람이 없으니 감시 시작 기준으로 본다
            start = self._watch_started_at or event.confirmed_at
        else:
            start = event.last_seen - s.report_before
        self._start_check(ExitCheck(confirmed_at=event.confirmed_at, last_seen=event.last_seen,
                                    window_start=start, window_end=event.confirmed_at + s.report_after,
                                    session=session))

    def _start_check(self, check: ExitCheck) -> None:
        self.check = check
        self.checks.append(check)

    # ──────────────────────────────────────────────
    def _has_report(self, check: ExitCheck, now: datetime) -> bool:
        return self.reports.has_closure(self.room, check.window_start, min(now, check.window_end))

    def _evaluate_check(self, now: datetime, light: LightStatus) -> list[Alert]:
        check, s = self.check, self.settings
        reported = self._has_report(check, now)
        window_over = now >= check.window_end
        alerts: list[Alert] = []
        empty_text = f"마지막 검출 {hm(check.last_seen)}" if check.last_seen else f"감시 시작 {hm(check.window_start)}부터"

        if light is LightStatus.ON:
            if check.light_alert_at is None:
                if reported:
                    alerts.append(self._alert(check, AlertKind.LIGHT_ON, now,
                                              f"{self.room}호 비어 있음, 조명 켜짐 (폐쇄 보고 있음, {empty_text}) → 조명·기기 확인"))
                elif now - check.confirmed_at >= s.light_wait:
                    alerts.append(self._alert(check, AlertKind.LIGHT_ON_10MIN, now,
                                              f"{self.room}호 비어 있음, 조명 10분째 켜짐 (폐쇄 보고 없음, {empty_text})"))
            elif now - check.light_alert_at >= s.light_repeat:
                minutes = int((now - check.confirmed_at).total_seconds() // 60)
                alerts.append(self._alert(check, AlertKind.LIGHT_REPEAT, now,
                                          f"{self.room}호 조명 아직 켜짐 (비어 있음 {minutes}분째)"))
        else:
            check.light_alert_at = None   # 꺼짐/알 수 없음 → 반복 멈춤
            if window_over and not reported and not check.report_alert_sent:
                check.report_alert_sent = True
                alerts.append(self._alert(check, AlertKind.REPORT_CHECK, now,
                                          f"{self.room}호 비어 있음 ({empty_text}), 폐쇄 보고 없음 → 문단속·보고 확인 요망"))

        if window_over:
            alerts += self._usage_end(check, now)
        return alerts

    def _alert(self, check: ExitCheck, kind: AlertKind, now: datetime, message: str) -> Alert:
        if kind in (AlertKind.LIGHT_ON, AlertKind.LIGHT_ON_10MIN, AlertKind.LIGHT_REPEAT):
            check.light_alert_at = now
        check.sent.append(kind)
        return Alert(kind, self.room, now, message,
                     {"last_seen": check.last_seen, "confirmed_at": check.confirmed_at,
                      "window": (check.window_start, check.window_end)})

    def _usage_end(self, check: ExitCheck, now: datetime, force: bool = False) -> list[Alert]:
        """이용 종료 알림은 보고 인정 범위가 끝난 뒤(보고 여부를 알 때) 한 번. force면 범위 중간이라도 지금까지로 낸다."""
        session = check.session
        if session is None or session.end is None or check.usage_end_sent:
            return []
        if not force and now < check.window_end:
            return []
        check.usage_end_sent = True
        reported = "있음" if self._has_report(check, now) else "없음"
        return [Alert(AlertKind.USAGE_END, self.room, now,
                      f"{self.room}호 이용 종료 {hm(session.end)}, {duration_text(session.end - session.start)}, 폐쇄 보고 {reported}",
                      {"start": session.start, "end": session.end, "from_watch_start": session.from_watch_start})]
