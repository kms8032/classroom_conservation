"""
304호 조명 기준을 정하기 위한 2단계: 사람이 켜짐/꺼짐을 검토할 CSV를 만든다 (light_review_pack.py 입력 형식).

자동 라벨 (사람이 고칠 초안, CLAUDE.md "자동 라벨을 먼저 달고 사람은 검토")
- CCTV 1이 적외선이면 꺼짐. 10월 사진에서 불이 꺼진 시각에는 낮에도 CCTV 1이 적외선이었다
  (10-18 07:40~11:00: 창문 빛으로 CCTV 2·3은 컬러인데 CCTV 1만 적외선)
- CCTV 1이 컬러면 dark_pct < 임시 기준 40 → 켜짐 (켜진 사진의 CCTV 1 dark_pct는 20~36에 몰려 있음)
- CCTV 1 사진이 없으면 모름
임시 기준 40은 초안을 만들기 위한 값일 뿐이다. 운영 기준값은 사람이 고친 정답으로 정한다.

검토용 사진: 사람이 조명을 판단하기 쉽게 CCTV 1·2·3을 한 장에 붙인다 (CCTV 1이 적외선이어도 2·3의 색으로 보임).
붙인 사진은 data/light/composite_304/ (학생이 찍혀 있어 커밋 안 함).

실행 (v2 폴더에서, 먼저 light_304_measure):
    uv run python -m scripts.light_304_review
    uv run python -m scripts.light_review_pack data/light/light_304_2026-10-13_2026-12-08.csv
"""

import csv
from pathlib import Path

import cv2
import numpy as np

from scripts.light_304_measure import OUT as MEASURE_CSV

V2 = Path(__file__).resolve().parent.parent
OUT = V2 / "data" / "light" / "light_304_2026-10-13_2026-12-08.csv"
COMPOSITE_DIR = V2 / "data" / "light" / "composite_304"
JUDGE = "CCTV 1"
DRAFT_THRESHOLD = 40.0
TILE = (800, 452)   # 2x2로 붙여 1600 폭 → 검토 화면에서 800으로 줄여도 칸마다 400 폭


def draft_label(row: dict) -> str:
    ir, dark = row[f"{JUDGE}_ir"], row[f"{JUDGE}_dark_pct"]
    if ir == "":
        return "모름"
    if ir == "1":
        return "꺼짐"
    return "켜짐" if float(dark) < DRAFT_THRESHOLD else "꺼짐"


def composite(row: dict, dst: Path) -> bool:
    if dst.exists():
        return True
    tiles = []
    for cam in ["CCTV 1", "CCTV 2", "CCTV 3"]:
        image = cv2.imread(row[f"{cam}_file"]) if row[f"{cam}_file"] else None
        tile = cv2.resize(image, TILE, interpolation=cv2.INTER_AREA) if image is not None else np.zeros((TILE[1], TILE[0], 3), np.uint8)
        cv2.putText(tile, cam, (12, 44), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 255, 255), 3)
        tiles.append(tile)
    tiles.append(np.zeros_like(tiles[0]))
    grid = np.vstack([np.hstack(tiles[:2]), np.hstack(tiles[2:])])
    return cv2.imwrite(str(dst), grid, [cv2.IMWRITE_JPEG_QUALITY, 85])


def main() -> None:
    COMPOSITE_DIR.mkdir(parents=True, exist_ok=True)
    with open(MEASURE_CSV, encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    out_rows = []
    for row in rows:
        day, hm = row["시각"].split()
        dst = COMPOSITE_DIR / f"{day}_{hm.replace(':', '-')}.jpg"
        label = draft_label(row)
        dark = row[f"{JUDGE}_dark_pct"]
        out_rows.append({
            "날짜": day, "시각": f"{hm}:00", "판정": label, "확정상태": "", "카메라": JUDGE, "예비사용": "",
            "적외선": "예" if row[f"{JUDGE}_ir"] == "1" else "", "지표": "dark_pct", "값": dark,
            "기준값": DRAFT_THRESHOLD, "차이": round(float(dark) - DRAFT_THRESHOLD, 2) if dark else "",
            "정답": label, "파일": str(dst) if composite(row, dst) else "",
        })
    with open(OUT, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(out_rows[0]))
        w.writeheader()
        w.writerows(out_rows)
    counts = {k: sum(r["판정"] == k for r in out_rows) for k in ["켜짐", "꺼짐", "모름"]}
    print(f"{len(out_rows)}장 초안 {counts} → {OUT}")


if __name__ == "__main__":
    main()
