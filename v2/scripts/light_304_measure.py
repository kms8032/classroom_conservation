"""
304호 조명 기준을 정하기 위한 1단계: 지금 있는 사진 전부의 조명 지표를 카메라별로 잰다.

왜 304호를 따로 재나
- 304호는 조명 설정이 없어 그림자 운영에서 조명이 늘 "알 수 없음"이다 (2026-12-10).
- 301호와 강의실 구조가 다르다: 창문이 화면에 거의 없어 낮·저녁 모습이 같고, 불을 끄면 CCTV 1·2는 적외선으로 바뀐다.
  그래서 301호 기준값을 옮기지 않고 304호 사진으로 다시 정한다.

사진: <root>/304/<cam 폴더>/<날짜>/<시각>.jpg. 폴더 번호 → CCTV 이름은 config/cameras.json의 기간별 매핑을 따른다
(12-08부터 번호가 바뀜). 맥 복사 흔적(._로 시작)은 건너뛴다.

결과: data/light/light_304_measure.csv (한 줄 = 한 시각, 카메라별 적외선 여부와 지표). 커밋 안 함.
실행 (v2 폴더에서):
    uv run python -m scripts.light_304_measure --root /home/user/data
"""

import argparse
import csv
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import cv2

from light import measure
from frames.camera_mapping import CameraMapping

V2 = Path(__file__).resolve().parent.parent
OUT = V2 / "data" / "light" / "light_304_measure.csv"
CAMERAS = ["CCTV 1", "CCTV 2", "CCTV 3", "CCTV 4"]
METRICS = ["dark_pct", "bright_pct", "brightness"]


def main() -> None:
    parser = argparse.ArgumentParser(description="304호 사진 전체의 조명 지표")
    parser.add_argument("--root", type=Path, default=Path("/home/user/data"))
    args = parser.parse_args()

    mapping = CameraMapping.from_file()
    rows: dict[datetime, dict] = defaultdict(dict)
    files = sorted(p for p in (args.root / "304").glob("cam*/*/*.jpg") if not p.name.startswith("._"))
    for i, path in enumerate(files, 1):
        at = datetime.strptime(f"{path.parent.name} {path.stem}", "%Y-%m-%d %H-%M-%S")
        camera = mapping.folders_on("304", at.date()).get(path.parent.parent.name)
        image = cv2.imread(str(path))
        if camera is None or image is None:
            continue
        m = measure(image)
        key = at.replace(second=0)   # 같은 시각 묶음 (카메라마다 초가 조금 다를 수 있음)
        rows[key][camera] = {"ir": int(m.is_infrared), **{k: round(getattr(m, k), 2) for k in METRICS}, "file": str(path)}
        if i % 200 == 0:
            print(f"{i}/{len(files)}", flush=True)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    header = ["시각"] + [f"{c}_{k}" for c in CAMERAS for k in ["ir", *METRICS, "file"]]
    with open(OUT, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(header)
        for at in sorted(rows):
            line = [f"{at:%Y-%m-%d %H:%M}"]
            for c in CAMERAS:
                cell = rows[at].get(c, {})
                line += [cell.get(k, "") for k in ["ir", *METRICS, "file"]]
            w.writerow(line)
    print(f"{len(rows)}개 시각 → {OUT}")


if __name__ == "__main__":
    main()
