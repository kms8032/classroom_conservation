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


# ── 재실 인원(기능 4) 연결 (2026-12-17) ──

def make_counting_runner(count, tmp_path):
    """CCTV 1·2 모두에 같은 사람 1명(좌석 ROI 안)이 찍히는 강의실."""
    store = RecordStore(":memory:")
    run_id = store.start_run("304", DAY, "shadow", {}, None)

    def detect(camera, image):
        return [Detection(10, 10, 30, 30, 0.9)]   # 중심 (20, 20)

    watcher = RoomWatcher("304", FakeTimetable(), ReportLog(), WatchSettings(enter_count=1))
    runner = RoomRunner("304", watcher, detect, store, run_id, RecordOnlySink(), light_config=None,
                        image_dir=tmp_path, count=count)
    return runner, store


def test_headcount_is_recorded_beside_people(tmp_path):
    from presence.person_count import count_people
    # 좌석 ROI는 CCTV 1에만 있다 → CCTV 2의 같은 사람은 인원에 넣지 않는다
    rois = {"CCTV 1": {"7": [[0, 0], [40, 0], [40, 40], [0, 40]]}}

    def count(detections, sizes, missing):
        return count_people(detections, rois, {}, image_sizes=sizes, missing=missing,
                            seat_image_sizes={"CCTV 1": (80, 60)})

    runner, store = make_counting_runner(count, tmp_path)
    runner.step(bundle(DAY.replace(hour=19)))
    people, headcount, detail = store.conn.execute(
        "SELECT people, headcount, headcount_detail FROM observations").fetchone()
    assert people == 2            # 퇴실 판정용: 카메라 두 대의 검출을 더함 (중복 포함)
    assert headcount == 1         # 재실 인원: 좌석 ROI 안만
    assert '"seats": ["7"]' in detail


def test_headcount_error_keeps_the_run_going(tmp_path):
    def count(detections, sizes, missing):
        raise ValueError("CCTV 1: 사진 크기 (80, 60)가 ROI 기준 (2688, 1520)와 다릅니다")

    runner, store = make_counting_runner(count, tmp_path)
    runner.step(bundle(DAY.replace(hour=19)))
    runner.step(bundle(DAY.replace(hour=19, second=10)))
    rows = store.conn.execute("SELECT people, headcount, headcount_detail FROM observations").fetchall()
    assert len(rows) == 2                                    # 퇴실·조명 판정은 계속 기록된다
    assert all(p == 2 and h is None and "사진 크기" in d for p, h, d in rows)


def test_without_counter_headcount_is_null(tmp_path):
    runner, store = make_counting_runner(None, tmp_path)
    runner.step(bundle(DAY.replace(hour=19)))
    assert store.conn.execute("SELECT headcount, headcount_detail FROM observations").fetchone() == (None, None)


def test_old_db_gets_headcount_columns_without_losing_rows(tmp_path):
    import sqlite3
    path = tmp_path / "old.db"
    old = sqlite3.connect(path)   # 12-17 이전 observations (인원 칸 없음)
    old.executescript("""
        CREATE TABLE runs (id INTEGER PRIMARY KEY, room TEXT NOT NULL, started_at TEXT NOT NULL,
                           mode TEXT NOT NULL, settings TEXT NOT NULL, git_commit TEXT);
        CREATE TABLE observations (id INTEGER PRIMARY KEY, run_id INTEGER NOT NULL, room TEXT NOT NULL, at TEXT NOT NULL,
            people INTEGER NOT NULL, missing TEXT NOT NULL, light_raw TEXT NOT NULL, light TEXT NOT NULL,
            presence TEXT NOT NULL, watching INTEGER NOT NULL, elapsed_ms INTEGER);
        INSERT INTO runs VALUES (1, '304', '2026-12-16 00:00:00', 'shadow', '{}', NULL);
        INSERT INTO observations VALUES (1, 1, '304', '2026-12-16 00:00:10', 3, '[]', '꺼짐', '꺼짐', '사람 있음', 1, 100);
    """)
    old.commit()
    old.close()

    store = RecordStore(path)
    store.add_observation(1, "304", DAY, 2, [], "꺼짐", "꺼짐", "사람 있음", True, 90, 1, {"seated": 1})
    rows = store.conn.execute("SELECT people, headcount FROM observations ORDER BY id").fetchall()
    assert rows == [(3, None), (2, 1)]                       # 옛 기록은 NULL로 남고 지워지지 않는다
    RecordStore(path)                                        # 두 번 열어도 칸을 또 더하려다 실패하지 않는다
