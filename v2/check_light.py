"""
스냅샷으로 조명 판정을 돌려 보고, 사람이 검토할 파일을 만든다.

만드는 파일 (v2/data/light/, 커밋하지 않음):
  light_<room>_<기간>.csv   묶음마다 판정 결과. "정답" 칸은 판정값으로 미리 채워 둔다
  light_<room>_<기간>.html  판정에 쓴 사진을 시각 순서로 보여주는 검토 화면 (브라우저로 열기)

검토 방법 (CLAUDE.md "라벨링: 자동 라벨을 먼저 달고, 사람은 검토하고 고친다"):
  1. HTML을 열어 사진을 훑어보고, 판정이 틀린 사진을 찾는다
     (기준값 근처 목록을 먼저 본다. 틀릴 가능성이 가장 높은 사진들이다)
  2. CSV에서 그 행의 "정답"을 고친다 (켜짐 / 꺼짐 / 모름)
  3. evaluate_light.py 로 정확도를 잰다
  주의: 정답 칸이 판정값으로 채워져 있어서 "그냥 맞겠지" 하고 넘기기 쉽다. 사진을 직접 보고 확인한다.

실행 (v2 폴더에서):
    uv run python check_light.py --root /Volumes/T9/data --room 301 --start 2026-12-01 --end 2026-12-02
"""

import argparse
import csv
import html
from collections import Counter, defaultdict
from datetime import datetime, timedelta
from pathlib import Path

from frames import SnapshotSource
from light import LightStatus, LightTracker, judge_light, load_light_config

OUT_DIR = Path(__file__).resolve().parent / "data" / "light"
NEAR_MARGIN = 1.0   # 기준값과 이만큼 이내면 "기준값 근처"로 따로 보여준다
CSV_FIELDS = ["날짜", "시각", "판정", "확정상태", "카메라", "예비사용", "적외선",
              "지표", "값", "기준값", "차이", "정답", "파일"]


def parse_date(text: str | None) -> datetime | None:
    return datetime.strptime(text, "%Y-%m-%d") if text else None


def write_html(path: Path, title: str, rows: list[dict], near: list[dict]) -> None:
    """사진 검토 화면. 이미지는 복사하지 않고 원본 경로를 가리킨다 (사진이 저장소 밖으로 나가지 않게)."""

    def card(row: dict) -> str:
        cls = {"켜짐": "on", "꺼짐": "off"}.get(row["판정"], "unknown")
        info = f'{row["날짜"]} {row["시각"]} · {row["판정"]}'
        detail = "적외선" if row["적외선"] == "예" else f'{row["지표"]} {row["값"]} (기준 {row["기준값"]})'
        img = f'<img loading="lazy" src="{html.escape(Path(row["파일"]).as_uri())}">' if row["파일"] else ""
        return (f'<div class="card {cls}">{img}<div class="t">{html.escape(info)}</div>'
                f'<div class="d">{html.escape(detail)} · {html.escape(row["카메라"])}</div></div>')

    by_date = defaultdict(list)
    for row in rows:
        by_date[row["날짜"]].append(row)

    parts = [f"<h1>{html.escape(title)}</h1>",
             f"<h2>기준값 근처 (차이 ±{NEAR_MARGIN} 이내) {len(near)}장 — 먼저 확인</h2>",
             '<div class="grid">' + "".join(card(r) for r in near) + "</div>"]
    for date, day_rows in by_date.items():
        parts.append(f"<h2>{date} ({len(day_rows)}장)</h2>")
        parts.append('<div class="grid">' + "".join(card(r) for r in day_rows) + "</div>")

    style = """
    body { font-family: sans-serif; margin: 16px; background: #111; color: #eee; }
    .grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(220px, 1fr)); gap: 8px; }
    .card { border: 3px solid #555; border-radius: 6px; padding: 4px; font-size: 12px; }
    .card img { width: 100%; display: block; }
    .on { border-color: #e6b800; } .off { border-color: #3a6ea5; } .unknown { border-color: #a33; }
    .t { font-weight: bold; margin-top: 4px; } .d { color: #aaa; }
    """
    path.write_text(f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>{html.escape(title)}</title>"
                    f"<style>{style}</style></head><body>{''.join(parts)}</body></html>", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="스냅샷으로 조명 판정 확인")
    parser.add_argument("--root", required=True, help="스냅샷 최상위 폴더 (그 아래에 <room>/ 폴더)")
    parser.add_argument("--room", default="301")
    parser.add_argument("--start", help="이 날짜부터 (YYYY-MM-DD)")
    parser.add_argument("--end", help="이 날짜까지, 그날 포함 (YYYY-MM-DD)")
    args = parser.parse_args()

    end = parse_date(args.end)
    if end is not None:
        end += timedelta(days=1) - timedelta(seconds=1)

    config = load_light_config(args.room)
    cameras = [rule.camera for rule in config.rules]   # 조명은 판정용·예비 카메라만 읽으면 된다
    source = SnapshotSource(args.root, args.room, cameras, start=parse_date(args.start), end=end)
    tracker = LightTracker(args.room, config.confirm_count)

    print(f"{args.room}호 조명 판정 — 카메라 순서: "
          + ", ".join(f"{r.camera}({r.metric} >= {r.threshold})" for r in config.rules))
    print(f"묶음 수: {len(source)}")

    rows = []
    for bundle in source:
        reading = judge_light(bundle, config)
        tracker.update(reading)
        rows.append({
            "날짜": f"{reading.captured_at:%Y-%m-%d}",
            "시각": f"{reading.captured_at:%H:%M:%S}",
            "판정": reading.status.value,
            "확정상태": tracker.status.value,
            "카메라": reading.camera or "",
            "예비사용": "예" if reading.used_backup else "",
            "적외선": "예" if reading.infrared else "",
            "지표": reading.metric or "",
            "값": "" if reading.value is None else reading.value,
            "기준값": "" if reading.threshold is None else reading.threshold,
            "차이": "" if reading.margin is None else reading.margin,
            "정답": reading.status.value if reading.status is not LightStatus.UNKNOWN else "",
            "파일": reading.source or "",
        })

    if not rows:
        print("묶음이 없습니다. --root, --room, 날짜를 확인해 주세요.")
        return

    # ── 요약 ──
    status_count = Counter(r["판정"] for r in rows)
    print("판정: " + ", ".join(f"{k} {v}" for k, v in status_count.items()))
    print(f"  적외선으로 꺼짐 확정: {sum(r['적외선'] == '예' for r in rows)}")
    print(f"  예비 카메라 사용: {sum(r['예비사용'] == '예' for r in rows)}")

    near = [r for r in rows if r["차이"] != "" and abs(r["차이"]) <= NEAR_MARGIN]
    near.sort(key=lambda r: abs(r["차이"]))
    print(f"기준값 근처 (±{NEAR_MARGIN}): {len(near)}장")
    for r in near[:10]:
        print(f"  {r['날짜']} {r['시각']}  {r['판정']}  {r['지표']} {r['값']} (차이 {r['차이']:+})")

    # 시간대별 켜짐 비율: 수업 시간·야간에 상식과 다른 판정이 있는지 한눈에 보기 위함
    print("시간대별 켜짐 / 전체:")
    hourly = defaultdict(lambda: [0, 0])
    for r in rows:
        hour = int(r["시각"][:2])
        hourly[hour][1] += 1
        hourly[hour][0] += r["판정"] == "켜짐"
    print("  " + "  ".join(f"{h:02d}시 {on}/{n}" for h, (on, n) in sorted(hourly.items())))

    # ── 파일 ──
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    period = f"{args.start or 'all'}_{args.end or 'all'}"
    csv_path = OUT_DIR / f"light_{args.room}_{period}.csv"
    html_path = OUT_DIR / f"light_{args.room}_{period}.html"
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:   # 엑셀에서 한글이 안 깨지게
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    write_html(html_path, f"{args.room}호 조명 판정 검토 ({period})", rows, near)
    print(f"CSV:  {csv_path}")
    print(f"HTML: {html_path}")


if __name__ == "__main__":
    main()
