"""
FrameSource 확인용 실행 파일.

스냅샷 폴더를 읽어 묶음이 몇 개인지, 카메라가 빠진 묶음이 얼마나 되는지 요약하고 앞쪽 몇 개를 보여준다.
평가 전에 "분모"(묶음 수, 완전한 묶음 수)를 확인하는 용도다.

실행 (v2 폴더에서):
    uv run python check_frames.py --root /mnt/d/data --room 301
    uv run python check_frames.py --root /mnt/d/data --room 301 --start 2026-11-20 --end 2026-11-21 --show 10
"""

import argparse
from collections import Counter
from datetime import datetime, timedelta

from frames import SnapshotSource
from stream.camera_info import load_camera_names


def parse_date(text: str | None) -> datetime | None:
    return datetime.strptime(text, "%Y-%m-%d") if text else None


def main() -> None:
    parser = argparse.ArgumentParser(description="스냅샷 FrameSource 확인")
    parser.add_argument("--root", required=True, help="스냅샷 최상위 폴더 (그 아래에 <room>/ 폴더)")
    parser.add_argument("--room", default="301")
    parser.add_argument("--start", help="이 날짜부터 (YYYY-MM-DD)")
    parser.add_argument("--end", help="이 날짜까지, 그날 포함 (YYYY-MM-DD)")
    parser.add_argument("--tolerance", type=float, default=30.0, help="같은 묶음으로 볼 시각 차이(초)")
    parser.add_argument("--show", type=int, default=5, help="앞에서부터 보여줄 묶음 수")
    args = parser.parse_args()

    end = parse_date(args.end)
    if end is not None:
        end += timedelta(days=1) - timedelta(seconds=1)  # 그날 23:59:59까지 포함

    camera_names = load_camera_names(args.room)
    source = SnapshotSource(
        args.root, args.room, camera_names,
        start=parse_date(args.start), end=end, tolerance_sec=args.tolerance,
    )

    print(f"{args.room}호 카메라: {', '.join(camera_names)}")
    print(f"묶음 수: {len(source)}")

    missing_count = Counter()
    complete = 0
    for index, bundle in enumerate(source):
        if bundle.is_complete:
            complete += 1
        missing_count.update(bundle.missing)
        if index < args.show:
            missing = f"  빠짐: {', '.join(bundle.missing)}" if bundle.missing else ""
            print(f"  {bundle.captured_at:%Y-%m-%d %H:%M:%S}  카메라 {len(bundle.frames)}대{missing}")

    print(f"완전한 묶음: {complete} / {len(source)}")
    for camera in camera_names:
        print(f"  {camera} 빠진 묶음: {missing_count[camera]}")


if __name__ == "__main__":
    main()
