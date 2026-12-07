"""
스냅샷 폴더 훑어보기: 묶음 수, 카메라별 빠진 횟수, 촬영 간격 분포, 날짜별 요약.

평가하기 전에 "분모"(묶음 수, 완전한 묶음 수)와 수집이 끊긴 구간을 확인하는 용도다.
이미지는 디코딩하지 않는다 (load_images=False). 시각과 경로만 본다.

실행 (v2 폴더에서):
    uv run python -m scripts.inspect_frames --room 301 --start 2026-11-20 --end 2026-11-30
    uv run python -m scripts.inspect_frames --room 304 --root /mnt/d/data
    uv run python -m scripts.inspect_frames --room 301 --raw     # 매핑 없이 폴더 이름 그대로
    uv run python -m scripts.inspect_frames --room 301 --every-minutes 60   # 정시 묶음 기준

--raw: config/cameras.json의 날짜가 아직 '미정'이어도 폴더 단위 통계를 볼 수 있게 한다.
       이때 카메라 이름은 논리 ID가 아니라 폴더 이름(cam1 등)이다.
"""

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timedelta
from pathlib import Path

from frames import CameraMapping, CameraMappingError, SnapshotSource
from scripts.data_root import resolve_data_root

# 촬영 간격 구간 (분). 10분·20분 수집이 기본이라 그 근처를 좁게 나눈다
GAP_BINS = [
    (0, 1, "1분 미만 (짧은 간격 캡처)"),
    (1, 9, "1~9분"),
    (9, 11, "9~11분 (10분 수집)"),
    (11, 19, "11~19분"),
    (19, 21, "19~21분 (20분 수집)"),
    (21, 60, "21~60분"),
    (60, 360, "1~6시간"),
    (360, float("inf"), "6시간 이상 (수집 중단?)"),
]
LONGEST_GAPS = 10
OUTAGE_MINUTES = 30   # 이보다 긴 간격만 '수집 중단 의심'으로 보여 준다 (20분 수집보다 넉넉하게)


def parse_day(text: str | None) -> datetime | None:
    return datetime.strptime(text, "%Y-%m-%d") if text else None


def raw_mapping(root: Path, room: str) -> CameraMapping:
    """폴더 이름을 그대로 카메라 이름으로 쓰는 매핑 (--raw)."""
    room_dir = root / room
    folders = sorted(p.name for p in room_dir.iterdir() if p.is_dir() and not p.name.startswith("."))
    return CameraMapping({room: {"periods": [
        {"from": None, "until": None, "folders": {name: name for name in folders}},
    ]}})


def gap_label(minutes: float) -> str:
    for low, high, label in GAP_BINS:
        if low <= minutes < high:
            return label
    return GAP_BINS[-1][2]


def main() -> None:
    parser = argparse.ArgumentParser(description="스냅샷 폴더 통계")
    parser.add_argument("--root", help="스냅샷 최상위 폴더. 없으면 .env의 DATA_ROOT")
    parser.add_argument("--room", default="301")
    parser.add_argument("--start", help="이 날짜부터 (YYYY-MM-DD)")
    parser.add_argument("--end", help="이 날짜까지, 그날 포함 (YYYY-MM-DD)")
    parser.add_argument("--tolerance", type=float, default=120.0, help="같은 묶음으로 볼 시각 차이(초)")
    parser.add_argument("--every-minutes", type=int, help="주면 이 간격의 기준 시각마다 묶음 (예: 60)")
    parser.add_argument("--raw", action="store_true", help="매핑 없이 폴더 이름 그대로 (날짜 미정일 때)")
    args = parser.parse_args()

    root = resolve_data_root(args.root)
    end = parse_day(args.end)
    if end is not None:
        end += timedelta(days=1) - timedelta(seconds=1)  # 그날 23:59:59까지 포함

    mapping = raw_mapping(root, args.room) if args.raw else CameraMapping.from_file()
    try:
        source = SnapshotSource(
            root, args.room,
            mapping=mapping,
            start=parse_day(args.start), end=end,
            every_minutes=args.every_minutes,
            tolerance_sec=args.tolerance,
            load_images=False,  # 통계에는 시각과 경로만 필요하다
        )
    except CameraMappingError as error:
        raise SystemExit(f"{error}\n→ 날짜 확정 전에는 --raw로 폴더 단위 통계를 볼 수 있습니다.")

    cameras = source.camera_names
    bundles = list(source)
    print(f"[{args.room}호] {root}  tolerance {args.tolerance:g}초"
          + (f", 기준 간격 {args.every_minutes}분" if args.every_minutes else "")
          + ("  (--raw: 폴더 이름 기준)" if args.raw else ""))
    if not bundles:
        print("묶음이 없습니다. --root, --room, 날짜를 확인해 주세요.")
        return

    # ── 1. 묶음 수 (평가의 분모) ──
    complete = sum(b.is_complete for b in bundles)
    print(f"\n기간: {bundles[0].captured_at:%Y-%m-%d %H:%M} ~ {bundles[-1].captured_at:%Y-%m-%d %H:%M}")
    print(f"묶음: {len(bundles)}개, 모든 카메라가 있는 묶음: {complete}개 ({complete / len(bundles):.1%})")

    # ── 2. 카메라별 사진 수와 빠진 횟수 ──
    print("\n카메라별 (분모 = 묶음 수)")
    print(f"  {'카메라':<10}{'사진':>8}{'빠짐':>8}{'빠진 비율':>10}")
    for camera in cameras:
        missed = sum(camera in b.missing for b in bundles)
        print(f"  {camera:<10}{len(bundles) - missed:>8}{missed:>8}{missed / len(bundles):>10.1%}")

    # ── 3. 촬영 간격 분포 (카메라별, 연속한 두 사진의 시각 차이) ──
    times: dict[str, list[datetime]] = defaultdict(list)
    for bundle in bundles:
        for camera, frame in bundle.frames.items():
            times[camera].append(frame.captured_at)

    print("\n촬영 간격 분포 (연속한 두 사진 사이)")
    all_gaps = []
    for camera in cameras:
        stamps = sorted(times[camera])
        gaps = [(b - a, a, b) for a, b in zip(stamps, stamps[1:])]
        all_gaps.extend((gap, camera, a, b) for gap, a, b in gaps)
        counts = Counter(gap_label(gap.total_seconds() / 60) for gap, _, _ in gaps)
        print(f"  {camera}: 간격 {len(gaps)}개")
        for _, _, label in GAP_BINS:
            if counts[label]:
                print(f"      {label:<24}{counts[label]:>7}")

    # 긴 간격은 수집이 멈춘 구간일 수 있다. 날짜를 직접 확인하라고 따로 보여 준다
    outages = [g for g in all_gaps if g[0] > timedelta(minutes=OUTAGE_MINUTES)]
    print(f"\n{OUTAGE_MINUTES}분 넘는 간격 (수집 중단 의심): {len(outages)}개"
          + (f", 긴 순서로 {LONGEST_GAPS}개" if len(outages) > LONGEST_GAPS else ""))
    for gap, camera, a, b in sorted(outages, reverse=True)[:LONGEST_GAPS]:
        hours = gap.total_seconds() / 3600
        print(f"  {camera:<10}{a:%Y-%m-%d %H:%M} → {b:%Y-%m-%d %H:%M}  ({hours:.1f}시간)")

    # ── 4. 날짜별 요약 ──
    print("\n날짜별 묶음 수와 카메라별 빠진 횟수")
    header = "".join(f"{c:>9}" for c in cameras)
    print(f"  {'날짜':<12}{'묶음':>6}{header}")
    by_day: dict[str, list] = defaultdict(list)
    for bundle in bundles:
        by_day[f"{bundle.captured_at:%Y-%m-%d}"].append(bundle)
    for day, day_bundles in sorted(by_day.items()):
        missed = "".join(f"{sum(c in b.missing for b in day_bundles):>9}" for c in cameras)
        print(f"  {day:<12}{len(day_bundles):>6}{missed}")


if __name__ == "__main__":
    main()
