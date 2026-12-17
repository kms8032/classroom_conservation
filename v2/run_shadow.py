"""
그림자 운영: 실제 카메라(RTSP)로 기능 1·3을 몇 초마다 판정하고, 알림은 보내지 않고 기록만 한다.

왜 "그림자"로 먼저 돌리나
- 슬랙 봇이 아직 없다. 그래도 카메라 → YOLO → 판정 → 알림 결정까지는 실제 조건에서 돌려 볼 수 있다.
- 학생들이 쓰는 채널에 시험 알림이 올라가지 않는다.
- 판정 기록(observations)을 남겨 두면, 나중에 슬랙 보고 기록을 붙여 그대로 다시 재생해 채점할 수 있다.
  스냅샷(10분)으로는 못 재던 "마지막 검출 후 7분 안 알림", "입실 후 2분 안 알림"을 여기서 잰다.

지금 한계
- 실시간 보고를 못 받는다 (봇 없음) → "확인 요망"은 '보고 없음' 기준으로 나온다. 채점은 나중에 재생으로 한다.
- 304호는 조명 기준값이 없다 (2026-12-10) → 조명은 항상 "알 수 없음", 조명 알림은 나오지 않는다.

기록: data/classroom.db (runs / observations / state_changes / alerts), 알림·재실 변화 순간 사진 data/shadow/
둘 다 커밋하지 않는다 (학생이 찍힌 사진과 DB, CLAUDE.md 데이터 규칙).
데이터 수집: 5분마다 원본 사진을 DATA_ROOT에도 저장한다 (--save-every, 0이면 끔. ops/snapshot_saver.py).

실행 (v2 폴더에서, Ctrl+C로 종료):
    uv run python run_shadow.py --room 304
    uv run python run_shadow.py --room 304 --interval 10 --conf 0.5
    uv run python run_shadow.py --room 304 301   # 한 프로세스에서 두 강의실 (모델 한 번만 올림)
"""

import argparse
import os
import signal
import subprocess
import time
from datetime import datetime
from pathlib import Path

os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp"   # CLAUDE.md: RTSP는 TCP 고정 (cv2 import 전에)

from detect.person_detector import PersonDetector  # noqa: E402
from detect.tiling import detect_wide  # noqa: E402
from frames import RtspSource  # noqa: E402
from light import load_light_config  # noqa: E402
from notify import ReportLog  # noqa: E402
from notify.alert_sink import RecordOnlySink  # noqa: E402
from ops.room_runner import RoomRunner  # noqa: E402
from ops.snapshot_saver import SnapshotSaver  # noqa: E402
from presence.person_count import count_people  # noqa: E402
from presence.room_watcher import RoomWatcher, WatchSettings  # noqa: E402
from presence.zone_loader import load_zones  # noqa: E402
from seat.seat_roi_loader import load_seat_image_sizes, load_seat_rois  # noqa: E402
from scripts.person_count_eval import CHOSEN, WIDE_METHODS, room_cameras  # noqa: E402
from scripts.data_root import resolve_data_root  # noqa: E402
from storage import RecordStore  # noqa: E402
from stream.camera_info import load_cameras  # noqa: E402

MODEL = "yolo26x-pose.pt"
WARMUP_SEC = 10   # 카메라 연결을 기다리는 시간 (첫 묶음이 "전부 빠짐"이 되지 않게)
STATUS_EVERY = 30  # 몇 번 판정마다 상태를 한 줄 찍나


def git_commit() -> str | None:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                              cwd=Path(__file__).parent, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def load_light_or_none(room: str):
    try:
        return load_light_config(room)
    except ValueError as e:
        print(f"[주의] {room}호 조명 설정 없음 → 조명은 '알 수 없음'으로 둔다 ({e})")
        return None


def load_schedule(room: str):
    try:
        from presence.timetable import load_timetable   # feat/finetune-target 브랜치에 있다
    except ImportError:
        raise SystemExit("presence/timetable.py가 없습니다. feat/finetune-target을 merge한 뒤 실행하세요.")
    return load_timetable(room)


def make_runner(room: str, args, store: RecordStore, settings: WatchSettings, detectors: dict) -> RoomRunner:
    run_id = store.start_run(room, datetime.now(), "shadow",
                             {"interval": args.interval, "max_age": args.max_age or args.interval, "conf": args.conf,
                              "imgsz": args.imgsz, "model": MODEL, "wide": CHOSEN[1], "rooms": args.room,
                              "headcount": {"conf": CHOSEN[2], "anchor": CHOSEN[3]},
                              "watch": settings.__dict__}, git_commit())
    # 광각(301호 CCTV 5)은 재실 인원에서 고른 방식(3분할)으로 검출한다 → 재생 시험(occupancy_detect)과 같은 조건
    _, wide_camera = room_cameras(room)
    tiles, wide_imgsz = WIDE_METHODS[CHOSEN[1]]

    def detect(camera, image):
        if camera == wide_camera:
            return detect_wide(detectors[wide_imgsz], image, tiles=tiles)
        return detectors[args.imgsz].detect(image)

    # 재실 인원(기능 4): 검증에서 고른 조합(CHOSEN: 좌석 1280, 광각 3분할, conf 0.25, bbox 중심)과 같게 센다.
    # 검출은 위 detect를 그대로 쓴다 (YOLO를 한 번 더 돌리지 않음)
    seat_rois, zones, seat_sizes = load_seat_rois(room), load_zones(room), load_seat_image_sizes(room)
    _, _, count_conf, anchor = CHOSEN

    def count(detections, image_sizes, missing):
        return count_people(detections, seat_rois, zones, image_sizes=image_sizes, missing=missing,
                            anchor=anchor, conf_sure=count_conf, seat_image_sizes=seat_sizes)

    watcher = RoomWatcher(room, load_schedule(room), ReportLog(), settings)   # 봇이 없어 보고는 비어 있음
    print(f"{room}호 그림자 운영 시작 (run {run_id})", flush=True)
    return RoomRunner(room, watcher, detect, store, run_id, RecordOnlySink(), load_light_or_none(room),
                      conf=args.conf, save_images=not args.no_images, count=count)


def main() -> None:
    parser = argparse.ArgumentParser(description="그림자 운영 (기록만, 슬랙 전송 안 함)")
    parser.add_argument("--room", nargs="+", default=["304"], help="강의실 여러 개 가능 (예: --room 304 301)")
    parser.add_argument("--interval", type=float, default=10.0, help="판정 간격(초)")
    parser.add_argument("--conf", type=float, default=0.5, help="사람으로 볼 검출 신뢰도")
    parser.add_argument("--imgsz", type=int, default=1280)
    parser.add_argument("--max-age", type=float, default=None, help="프레임 유효 시간(초), 기본 = 판정 간격")
    parser.add_argument("--no-images", action="store_true", help="알림·재실 변화 순간 사진을 저장하지 않음")
    parser.add_argument("--save-every", type=int, default=5,
                        help="데이터 수집용 원본 사진을 DATA_ROOT에 저장하는 간격(분), 0이면 저장 안 함")
    args = parser.parse_args()

    # 강의실 여러 개를 한 프로세스에서 돈다: YOLO 모델을 한 번만 올려 메모리를 아낀다.
    # (12-10 강의실마다 프로세스를 따로 띄웠을 때 WSL 메모리 할당 실패가 나고 SSH가 끊겼다)
    settings = WatchSettings()
    store = RecordStore()
    sizes = {args.imgsz, WIDE_METHODS[CHOSEN[1]][1]}
    detectors = {size: PersonDetector(MODEL, imgsz=size) for size in sizes}
    runners = [make_runner(room, args, store, settings, detectors) for room in args.room]

    # 데이터 수집: 판정에 쓴 화면을 그대로 저장한다 (카메라에 추가로 접속하지 않음, ops/snapshot_saver.py)
    savers = {}
    if args.save_every:
        root = resolve_data_root(None)
        savers = {room: SnapshotSaver(room, root, args.save_every) for room in args.room}
        print(f"사진 저장: {root}, {args.save_every}분 간격", flush=True)

    stop = False

    def on_signal(*_):
        nonlocal stop
        stop = True
    signal.signal(signal.SIGTERM, on_signal)
    signal.signal(signal.SIGINT, on_signal)

    # 프레임 유효 시간 = 판정 간격. 기본값 2초로는 RTSP가 5초씩 멈출 때마다 카메라가 "빠짐"이 되어
    # (12-10 첫 실행: 묶음의 35~40%) 3분 연속 판정이 거의 성립하지 않았다.
    # 판정 간격 안의 프레임이면 "그 판정 사이에 그 카메라가 본 모습"이므로 유효로 본다.
    # 그보다 오래 멈추면 그대로 빠짐 → 퇴실을 확정하지 않는다는 규칙은 유지.
    max_age = args.max_age or args.interval
    sources = [RtspSource(r.room, load_cameras(r.room), max_age_sec=max_age) for r in runners]
    for source in sources:
        source.start()
    print(f"기록: {store.path}, {args.interval}초 간격", flush=True)
    try:
        time.sleep(WARMUP_SEC)
        count = 0
        while not stop:
            started = time.monotonic()
            for runner, source in zip(runners, sources):
                bundle = source.read()
                runner.step(bundle)
                if runner.room in savers:
                    savers[runner.room].step(bundle)
                if count % STATUS_EVERY == 0:
                    w = runner.watcher
                    print(f"{bundle.captured_at:%m-%d %H:%M:%S} {runner.room}호 재실 {w.presence.status.value}"
                          f" · 조명 {runner.light.status.value} · 감시 {'중' if w.watching else '밖'}"
                          f" · 빠진 카메라 {bundle.missing or '없음'}", flush=True)
            count += 1
            time.sleep(max(0.0, args.interval - (time.monotonic() - started)))
    finally:
        for source in sources:
            source.close()
        store.close()
        print("종료", flush=True)


if __name__ == "__main__":
    main()
