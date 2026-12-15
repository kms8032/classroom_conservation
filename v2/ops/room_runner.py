"""
운영 루프의 "판정 한 번": 묶음 하나 → 검출 → 사람 수 → 조명 → RoomWatcher → 기록·알림.

    FrameBundle ─→ detect(카메라별) ─→ people_present ─┐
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
from presence.presence_tracker import Observation, people_present
from presence.room_watcher import RoomWatcher
from presence.watch_window import is_watching
from storage import RecordStore

SHADOW_DIR = Path(__file__).resolve().parent.parent / "data" / "shadow"
LIGHT_UNKNOWN_AFTER = timedelta(minutes=5)   # 카메라 끊김 알림(camera_health)과 같은 5분
SAVE_WIDTH = 960   # 확인용 사진은 줄여서 저장 (판정에는 원본을 씀)

Detect = Callable[[str, object], list]   # (카메라, BGR 사진) → [Detection]


class RoomRunner:
    def __init__(self, room: str, watcher: RoomWatcher, detect: Detect, store: RecordStore, run_id: int,
                 sink: AlertSink, light_config: LightConfig | None, conf: float = 0.5,
                 save_images: bool = True, image_dir: Path = SHADOW_DIR):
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

    def step(self, bundle: FrameBundle) -> list:
        started = time.perf_counter()
        now = bundle.captured_at

        detections = {camera: self.detect(camera, frame.image) for camera, frame in bundle.frames.items()}
        people = people_present(detections, self.conf)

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
                                   is_watching(self.watcher.schedule, now), elapsed_ms)
        return alerts

    def _save_images(self, bundle: FrameBundle, reason: str) -> str:
        folder = self.image_dir / self.room / f"{bundle.captured_at:%Y-%m-%d}" / f"{bundle.captured_at:%H-%M-%S}_{reason.replace(' ', '')}"
        folder.mkdir(parents=True, exist_ok=True)
        for camera, frame in bundle.frames.items():
            image = frame.image
            scale = SAVE_WIDTH / image.shape[1]
            small = cv2.resize(image, (SAVE_WIDTH, int(image.shape[0] * scale)), interpolation=cv2.INTER_AREA)
            cv2.imwrite(str(folder / f"{camera.replace(' ', '')}.jpg"), small)
        return str(folder)
