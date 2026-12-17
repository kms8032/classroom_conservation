"""
운영 루프의 "판정 한 번": 묶음 하나 → 검출 → 사람 수 → 조명 → RoomWatcher → 기록·알림.

    FrameBundle ─→ detect(카메라별) ─→ people_present ─┐
                                   └→ count(재실 인원, 기능 4) ─────────→ RecordStore (기록만, 알림에는 안 씀)
               └→ judge_light → LightTracker ─────────┼→ RoomWatcher.update → [Alert] → AlertSink
                                                       └→ RecordStore (판정, 상태 변화, 알림)

카메라 반복(몇 초마다 read)은 run_shadow.py가 한다. 이 클래스는 묶음 하나만 받으므로
가짜 묶음·가짜 검출기로 pytest를 할 수 있다 (실제 카메라·YOLO 없이).

알림이 나가거나 재실 상태가 바뀐 순간의 사진은 data/shadow/에 저장한다 (나중에 사람이 확인하려고).
학생이 찍힌 사진이라 로컬에만 두고 커밋하지 않는다 (data/**/*.jpg는 .gitignore).
"""

import time
from collections.abc import Callable
from datetime import timedelta
from pathlib import Path

import cv2

from frames import FrameBundle
from light import LightConfig, LightReading, LightStatus, LightTracker, judge_light
from notify.alert_sink import AlertSink
from presence.camera_health import CameraHealth
from presence.person_count import CountResult
from presence.presence_tracker import Observation, people_present
from presence.room_watcher import RoomWatcher
from presence.watch_window import is_watching
from storage import RecordStore

SHADOW_DIR = Path(__file__).resolve().parent.parent / "data" / "shadow"
LIGHT_UNKNOWN_AFTER = timedelta(minutes=5)   # 카메라 끊김 알림(camera_health)과 같은 5분
SAVE_WIDTH = 960   # 확인용 사진은 줄여서 저장 (판정에는 원본을 씀)

Detect = Callable[[str, object], list]   # (카메라, BGR 사진) → [Detection]
# (카메라별 검출, 카메라별 사진 크기, 빠진 카메라) → CountResult. presence.person_count.count_people을 감싼 것
Count = Callable[[dict, dict, list], CountResult]


class RoomRunner:
    def __init__(self, room: str, watcher: RoomWatcher, detect: Detect, store: RecordStore, run_id: int,
                 sink: AlertSink, light_config: LightConfig | None, conf: float = 0.5,
                 save_images: bool = True, image_dir: Path = SHADOW_DIR, count: Count | None = None):
        self.room = room
        self.watcher = watcher
        self.detect = detect
        self.store = store
        self.run_id = run_id
        self.sink = sink
        self.light_config = light_config   # None이면 조명 기준값이 없는 강의실 (304호, 2026-12-10) → 항상 "알 수 없음"
        # 조명 판정이 5분 넘게 안 되면(카메라 전부 끊김) "알 수 없음" → 조명 반복 알림이 멈춘다 (2026-12-11)
        self.light = LightTracker(room, confirm_count=light_config.confirm_count if light_config else 2,
                                  unknown_after=LIGHT_UNKNOWN_AFTER)
        self.conf = conf
        self.save_images = save_images
        self.image_dir = image_dir
        self.health: CameraHealth | None = None   # 첫 묶음에서 카메라 목록을 보고 만든다
        self.count = count                 # None이면 재실 인원을 계산하지 않는다 (headcount = NULL)
        self._count_error: str | None = None

    def step(self, bundle: FrameBundle) -> list:
        started = time.perf_counter()
        now = bundle.captured_at

        detections = {camera: self.detect(camera, frame.image) for camera, frame in bundle.frames.items()}
        people = people_present(detections, self.conf)
        headcount, headcount_detail = self._headcount(bundle, detections)

        if self.light_config is not None:
            reading = judge_light(bundle, self.light_config)
        else:
            reading = LightReading(room=self.room, captured_at=now, status=LightStatus.UNKNOWN)
        light_change = self.light.update(reading)

        # 5분 넘게 끊긴 카메라는 빼고 판정한다 (camera_health, 12-10 결정)
        if self.health is None:
            self.health = CameraHealth(self.room, sorted(set(bundle.frames) | set(bundle.missing)))
        judged_missing, blind, camera_alerts = self.health.update(now, bundle.missing)

        presence_before = self.watcher.presence.status
        alerts = camera_alerts + self.watcher.update(Observation(now, people, judged_missing, blind), self.light.status)
        presence_after = self.watcher.presence.status

        # ── 기록 ──
        if light_change is not None:
            self.store.add_state_change(self.run_id, self.room, now, "light", light_change.before.value, light_change.after.value)
        if presence_after is not presence_before:
            self.store.add_state_change(self.run_id, self.room, now, "presence", presence_before.value, presence_after.value)
        image_dir = None
        if self.save_images and (alerts or presence_after is not presence_before):
            reason = alerts[0].kind.value if alerts else presence_after.value
            image_dir = self._save_images(bundle, reason)
        for alert in alerts:
            sent = self.sink.send(alert) if alert.notify else False   # 상한을 넘은 알림은 보내지 않고 기록만
            self.store.add_alert(self.run_id, alert, sent, image_dir)
        elapsed_ms = int((time.perf_counter() - started) * 1000)
        self.store.add_observation(self.run_id, self.room, now, people, list(bundle.missing), reading.status.value,
                                   self.light.status.value, presence_after.value,
                                   is_watching(self.watcher.schedule, now), elapsed_ms, headcount, headcount_detail)
        return alerts

    def _headcount(self, bundle: FrameBundle, detections: dict) -> tuple[int | None, dict | None]:
        """재실 인원(기능 4). 퇴실·이용 판정(people)과 따로 계산해 기록만 한다.

        people은 모든 카메라의 검출을 더한 값이라 두 카메라에 찍힌 사람을 두 번 센다 ("있나/없나"만 보면 되므로).
        여기서는 좌석 ROI·교탁·복도 구역 안만 세서 실제 인원에 가깝게 한다 (304호 10월 검증 92.5%, ±1 99.2%).

        사진 크기가 ROI 기준과 다르면(카메라 설정 변경) count_people이 ValueError를 낸다.
        이때 그림자 운영 전체를 멈추지 않고 인원만 NULL로 남긴다 (퇴실·조명 판정은 계속해야 하므로).
        """
        if self.count is None:
            return None, None
        sizes = {camera: (frame.image.shape[1], frame.image.shape[0]) for camera, frame in bundle.frames.items()}
        try:
            result = self.count(detections, sizes, list(bundle.missing))
        except ValueError as e:
            if str(e) != self._count_error:   # 같은 오류를 10초마다 찍지 않게 바뀔 때만 알린다
                print(f"[주의] {self.room}호 재실 인원 계산 안 됨: {e}", flush=True)
                self._count_error = str(e)
            return None, {"error": str(e)}
        self._count_error = None
        return result.total, {"seated": result.seated, "zones": result.zone_counts,
                              "seats": sorted(result.occupied_seats)}

    def _save_images(self, bundle: FrameBundle, reason: str) -> str:
        folder = self.image_dir / self.room / f"{bundle.captured_at:%Y-%m-%d}" / f"{bundle.captured_at:%H-%M-%S}_{reason.replace(' ', '')}"
        folder.mkdir(parents=True, exist_ok=True)
        for camera, frame in bundle.frames.items():
            image = frame.image
            scale = SAVE_WIDTH / image.shape[1]
            small = cv2.resize(image, (SAVE_WIDTH, int(image.shape[0] * scale)), interpolation=cv2.INTER_AREA)
            cv2.imwrite(str(folder / f"{camera.replace(' ', '')}.jpg"), small)
        return str(folder)
