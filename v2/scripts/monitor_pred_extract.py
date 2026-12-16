"""
광각 사진에서 중앙 모니터 상태(기능 6 규칙, screen_judge)를 날짜별로 뽑아 data/screen/monitor_pred_<room>.csv에 더한다.

왜: 기능 7 규칙 채점(class_rule_monitor_eval)과 파인튜닝 데이터(finetune/class_state/build_dataset)가 이 CSV의
    "모니터" 값을 힌트로 쓴다. 정답 날짜를 늘리면 그 날짜의 모니터 값도 같은 규칙으로 있어야 한다.
    (기존 11일치는 커밋 안 한 일회성 코드로 뽑았다. 같은 계산을 다시 할 수 있게 스크립트로 남긴다, 2026-12-16)

- 판정은 운영과 같은 screen_judge + config/screens_<room>.json 기준값. 사진 묶음은 정답 화면(make_state_labels)과 같은
  SnapshotSource로 읽어서 시각이 정답 CSV의 "시각"과 그대로 맞는다
- 이미 있는 날짜를 다시 뽑으면 그 날짜 줄만 바꾼다 (다른 날짜는 그대로)

실행 (v2 폴더에서):
    uv run python -m scripts.monitor_pred_extract --root /home/user/data --date 2026-12-03 2026-12-04
결과: data/screen/monitor_pred_<room>.csv   날짜,시각,모니터(OFF/DESKTOP/CONTENT/UNKNOWN),적외선
"""

import argparse
import csv
from collections import Counter
from datetime import datetime, timedelta
from pathlib import Path

from frames import SnapshotSource
from screen.screen_config import load_screen_config
from screen.screen_judge import judge_screen

OUT_DIR = Path(__file__).resolve().parent.parent / "data" / "screen"
FIELDS = ["날짜", "시각", "모니터", "적외선"]


def main() -> None:
    parser = argparse.ArgumentParser(description="중앙 모니터 상태 뽑기 (날짜별)")
    parser.add_argument("--root", required=True)
    parser.add_argument("--room", default="301")
    parser.add_argument("--date", nargs="+", required=True, help="YYYY-MM-DD (여러 개 가능)")
    args = parser.parse_args()

    config = load_screen_config(args.room)
    out = OUT_DIR / f"monitor_pred_{args.room}.csv"
    rows = []
    if out.exists():
        with open(out, encoding="utf-8-sig") as f:
            rows = [r for r in csv.DictReader(f) if r["날짜"] not in args.date]

    for day in args.date:
        start = datetime.strptime(day, "%Y-%m-%d")
        source = SnapshotSource(args.root, args.room, [config.camera], start=start,
                                end=start + timedelta(days=1) - timedelta(seconds=1))
        counts = Counter()
        for bundle in source:
            frame = bundle.frames.get(config.camera)
            if frame is None:
                continue
            reading = judge_screen(bundle, config)
            rows.append({"날짜": day, "시각": f"{frame.captured_at:%H:%M:%S}",
                         "모니터": reading.status.label, "적외선": reading.infrared})
            counts[reading.status.label] += 1
        print(f"{day}: {sum(counts.values())}장 {dict(counts)}")

    rows.sort(key=lambda r: (r["날짜"], r["시각"]))
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print(out)


if __name__ == "__main__":
    main()
