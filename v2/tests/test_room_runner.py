"""
운영 루프 한 걸음(RoomRunner)과 SQLite 기록(RecordStore) 테스트. 카메라·YOLO 없이 가짜 묶음과 가짜 검출기를 쓴다.

실행 (v2 폴더에서):
    uv run python -m pytest tests/test_room_runner.py
"""

from datetime import datetime, time, timedelta

import numpy as np

from detect.person_detector import Detection
from frames import Frame, FrameBundle
from notify import ReportLog
from notify.alert_sink import RecordOnlySink
from ops.room_runner import RoomRunner
from presence.alerts import AlertKind
from presence.room_watcher import RoomWatcher, WatchSettings
from storage import RecordStore

DAY = datetime(2026, 12, 10)
CAMS = ["CCTV 1", "CCTV 2"]


class FakeTimetable:
    def is_monitoring(self, now: datetime) -> bool:
        return now.time() >= time(18, 5)


def bundle(at: datetime, missing=()) -> FrameBundle:
    image = np.zeros((60, 80, 3), np.uint8)
    frames = {c: Frame("304", c, at, "rtsp", image=image) for c in CAMS if c not in missing}
    return FrameBundle("304", at, frames, list(missing))


def make_runner(people_at, tmp_path):
    """people_at(시각) → 그 시각에 CCTV 1에서 검출할 사람 수."""
    store = RecordStore(":memory:")
    run_id = store.start_run("304", DAY, "shadow", {}, None)
    clock = {"now": DAY}

    def detect(camera, image):
        n = people_at(clock["now"]) if camera == "CCTV 1" else 0
        return [Detection(0, 0, 10, 10, 0.9)] * n

    watcher = RoomWatcher("304", FakeTimetable(), ReportLog(), WatchSettings(enter_count=1))
    runner = RoomRunner("304", watcher, detect, store, run_id, RecordOnlySink(), light_config=None,
                        image_dir=tmp_path)
    return runner, store, clock


def run(runner, clock, start: datetime, end: datetime, step=timedelta(seconds=10), missing=()):
    alerts = []
    t = start
    while t <= end:
        clock["now"] = t
        alerts += runner.step(bundle(t, missing))
        t += step
    return alerts


def test_shadow_run_records_observations_changes_and_unsent_alerts(tmp_path):
    leave = DAY.replace(hour=21)
    runner, store, clock = make_runner(lambda t: 2 if t < leave else 0, tmp_path)
    alerts = run(runner, clock, DAY.replace(hour=20, minute=55), DAY.replace(hour=21, minute=10))

    kinds = [a.kind for a in alerts]
    assert AlertKind.USAGE_ONGOING in kinds and AlertKind.REPORT_CHECK in kinds   # 조명 모름 → 보고 확인만
    db = store.conn
    assert db.execute("SELECT COUNT(*) FROM observations").fetchone()[0] == 91          # 15분 / 10초 + 1
    assert db.execute("SELECT COUNT(*) FROM alerts WHERE sent = 0").fetchone()[0] == len(alerts)
    changes = db.execute("SELECT before, after FROM state_changes WHERE target = 'presence'").fetchall()
    assert changes == [("알 수 없음", "사람 있음"), ("사람 있음", "비어 있음")]
    lights = db.execute("SELECT DISTINCT light FROM observations").fetchall()
    assert lights == [("알 수 없음",)]                                                  # 304호는 조명 기준값 없음


def test_alert_moment_images_are_saved(tmp_path):
    leave = DAY.replace(hour=21)
    runner, store, clock = make_runner(lambda t: 1 if t < leave else 0, tmp_path)
    run(runner, clock, DAY.replace(hour=20, minute=59), DAY.replace(hour=21, minute=7))
    folders = [row[0] for row in store.conn.execute("SELECT image_dir FROM alerts WHERE kind = ?", (AlertKind.REPORT_CHECK.value,))]
    assert folders and (tmp_path / "304").exists()
    saved = sorted(p.name for p in (tmp_path / "304").rglob("*.jpg"))
    assert "CCTV1.jpg" in saved


def test_all_cameras_missing_does_not_confirm_exit(tmp_path):
    runner, store, clock = make_runner(lambda t: 1, tmp_path)
    run(runner, clock, DAY.replace(hour=20), DAY.replace(hour=20, minute=1))
    alerts = run(runner, clock, DAY.replace(hour=20, minute=2), DAY.replace(hour=20, minute=30), missing=CAMS)
    assert not [a for a in alerts if a.kind is AlertKind.REPORT_CHECK]   # 카메라가 끊겼을 뿐 → 퇴실 아님
