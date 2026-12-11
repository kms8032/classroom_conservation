"""
카메라가 오래 끊겼을 때의 처리 (2026-12-10 사용자 결정: 끊김 기준 5분, 5분 넘게 끊기면 남은 카메라로 판정).

왜 필요한가
- 퇴실 판정은 "빠진 카메라가 있으면 확정하지 않는다"(사람이 있는데 비어 있다고 볼 위험). 짧은 끊김에는 맞는 규칙이다.
- 그런데 카메라 한 대가 몇 시간 꺼져 있으면 그동안 기능 1이 조용히 멈춘다. 알림이 없는 게
  "문제 없음"인지 "카메라 고장"인지 구분할 수 없다.

규칙
- 한 카메라가 DOWN_AFTER(5분) 넘게 연속으로 빠지면
  ① "카메라 끊김" 알림 (한 번), ② 그 카메라는 "빠짐"에서 빼고 남은 카메라로 판정한다 (blind로 표시)
  → 그 뒤 나가는 기능 1·3 알림에는 "CCTV 2 없이 판정"이 붙는다 (RoomWatcher).
- 다시 연결되면 "카메라 복구 (끊김 N분)" 알림. 5분이 안 된 짧은 끊김은 알림 없이 지금처럼 "빠짐"으로만 처리.
- 강의실 카메라가 모두 5분 넘게 끊기면 "카메라 전체 끊김 → 판정 중단". 볼 카메라가 없으니 빠짐을 그대로 둔다.
- 남은 카메라로 판정하는 위험: 끊긴 카메라 앞에만 사람이 있으면 "비어 있음"으로 잘못 알릴 수 있다.
  그래서 알림 문구에 어느 카메라 없이 판정했는지를 밝힌다.

판정 코드와 같이 now를 인자로 받는다 (재생 시험·pytest 가능).
"""

from datetime import datetime, timedelta

from presence.alerts import Alert, AlertKind, duration_text, hm

DOWN_AFTER = timedelta(minutes=5)


class CameraHealth:
    def __init__(self, room: str, cameras: list[str], down_after: timedelta = DOWN_AFTER):
        self.room = room
        self.cameras = list(cameras)
        self.down_after = down_after
        self.down_since: dict[str, datetime] = {}   # 지금 빠져 있는 카메라 → 빠지기 시작한 시각
        self.reported: set[str] = set()              # "끊김" 알림을 낸 카메라
        self.all_down_reported = False

    def update(self, now: datetime, missing) -> tuple[tuple[str, ...], tuple[str, ...], list[Alert]]:
        """(판정에 쓸 빠짐, 없이 판정하는 카메라, 알림)."""
        missing = set(missing)
        alerts: list[Alert] = []

        for camera in sorted(set(self.down_since) - missing):   # 다시 들어온 카메라
            since = self.down_since.pop(camera)
            if camera in self.reported:
                self.reported.discard(camera)
                alerts.append(Alert(AlertKind.CAMERA_UP, self.room, now,
                                    f"{self.room}호 {camera} 연결 복구 (끊김 {duration_text(now - since)})",
                                    {"camera": camera, "since": since}))
        if self.all_down_reported and len(missing) < len(self.cameras):
            self.all_down_reported = False
        for camera in missing:
            self.down_since.setdefault(camera, now)

        long_down = {c for c, since in self.down_since.items() if now - since >= self.down_after}
        if self.cameras and long_down >= set(self.cameras):
            # 전부 끊김: 남은 카메라가 없으니 판정 중단 (빠짐 그대로 → 퇴실 확정 안 함)
            if not self.all_down_reported:
                self.all_down_reported = True
                self.reported |= long_down
                since = min(self.down_since.values())
                alerts.append(Alert(AlertKind.CAMERA_ALL_DOWN, self.room, now,
                                    f"{self.room}호 카메라 전체 끊김 ({hm(since)}부터) → 판정 중단",
                                    {"since": since}))
            return tuple(sorted(missing)), (), alerts

        for camera in sorted(long_down - self.reported):
            self.reported.add(camera)
            since = self.down_since[camera]
            alerts.append(Alert(AlertKind.CAMERA_DOWN, self.room, now,
                                f"{self.room}호 {camera} 연결 끊김 ({hm(since)}부터) → 남은 카메라로 판정",
                                {"camera": camera, "since": since}))
        judged_missing = tuple(sorted(missing - long_down))
        return judged_missing, tuple(sorted(long_down)), alerts
