"""
중앙 모니터 상태(기능 6) 정답 매기기 화면 (HTML 한 파일).

- 광각 CCTV 5에서 모니터 4대가 있는 띠만 잘라 보여준다 (사진 전체보다 작아 빨리 넘길 수 있다)
- 키보드: 1 꺼짐 / 2 바탕화면 / 3 수업 자료 / 4 모름 → 고르면 다음 사진으로. ←/→ 이동, M 메모
- 고른 값은 브라우저에 자동 저장되고, 끝나면 "CSV 저장"으로 내려받는다 (make_state_labels.py와 같은 방식)

일부러 하는 것
- 화면 ROI(측정하는 영역) 테두리만 얇게 그린다. "어느 화면을 보는지"는 정답 기준이라 탐지 결과가 아니다.
일부러 하지 않는 것
- 규칙의 판정이나 특징 값을 보여주지 않는다. 정답이 규칙에 끌려가지 않게 하기 위함이다.
- 켜져 있을 것 같은 시각만 고르지 않는다. 매 정시(--every-minutes) 전 시간대를 그대로 넣는다
  (밤·적외선 사진이 빠지면 "적외선에서도 화면이 보이나"를 잴 수 없다).

실행 (v2 폴더에서):
    uv run python -m scripts.screen_label_pack --start 2026-10-22 --end 2026-12-04
결과 (사진이 들어 있으므로 커밋 안 됨, 밖으로 보내지 않는다):
    data/labels/screen_301_<시작>_<끝>.html → 내려받은 CSV를 data/labels/ 로 옮긴다
"""

import argparse
import base64
import html
import json
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from frames.snapshot_source import SnapshotSource
from scripts.data_root import resolve_data_root
from screen.screen_config import load_screen_config

OUT_DIR = Path(__file__).resolve().parent.parent / "data" / "labels"
STRIP_Y = (450, 1000)       # 모니터 4대가 다 들어가는 띠 (광각 원본 픽셀, config/screens_301.json 기준)
STRIP_X = (250, 3050)
STRIP_W = 1400              # 띠를 이 너비로 줄인다 (글씨가 판서인지 바탕화면인지 알아볼 수 있는 크기)
JPEG_QUALITY = 80
LABELS = [("OFF", "꺼짐"), ("DESKTOP", "바탕화면"), ("CONTENT", "수업 자료"), ("UNSURE", "모름")]

CRITERIA = [
    ("꺼짐 (1)", "4대 모두 꺼짐. 검은 유리에 방이 비쳐 보이는 것은 꺼짐"),
    ("바탕화면 (2)", "1대 이상 켜져 있고, 켜진 화면이 모두 수업 자료가 아님 (바탕화면, 잠금화면, 로그인 화면, 빈 창, 작업 표시줄만)"),
    ("수업 자료 (3)", "1대라도 수업 자료를 보여줌 (판서, 슬라이드, 코드, 문서, 웹페이지, 영상). 바탕화면 위에 작은 창 하나만 떠 있으면 바탕화면"),
    ("모름 (4)", "사람·물건이 가리거나 너무 어두워 판단할 수 없음 → 메모에 이유"),
    ("메모", "일부만 켜져 있으면 '일부만 켜짐'처럼 남긴다. 적외선(흑백) 사진에서 켜졌는지 알아보기 어려우면 '적외선 애매'"),
]


def strip_image(image: np.ndarray, screens: dict) -> np.ndarray:
    """모니터 띠만 잘라 ROI 테두리를 그린 이미지."""
    out = image.copy()
    for name, poly in screens.items():
        pts = np.round(np.array(poly)).astype(np.int32)
        cv2.polylines(out, [pts], True, (0, 220, 0), 2, cv2.LINE_AA)
        x, y = pts.min(axis=0)
        cv2.putText(out, name, (int(x) + 8, int(y) + 40), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (0, 0, 0), 6, cv2.LINE_AA)
        cv2.putText(out, name, (int(x) + 8, int(y) + 40), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (0, 255, 255), 2, cv2.LINE_AA)
    strip = out[STRIP_Y[0]:STRIP_Y[1], STRIP_X[0]:STRIP_X[1]]
    h = int(strip.shape[0] * STRIP_W / strip.shape[1])
    return cv2.resize(strip, (STRIP_W, h), interpolation=cv2.INTER_AREA)


def to_data_uri(image: np.ndarray) -> str:
    ok, buf = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
    if not ok:
        raise OSError("JPEG 인코딩 실패")
    return "data:image/jpeg;base64," + base64.b64encode(buf).decode()


def main() -> None:
    parser = argparse.ArgumentParser(description="중앙 모니터 상태 정답 매기기 화면")
    parser.add_argument("--room", default="301")
    parser.add_argument("--root", help="스냅샷 최상위 폴더 (안 주면 .env의 DATA_ROOT)")
    parser.add_argument("--start", required=True, type=datetime.fromisoformat)
    parser.add_argument("--end", required=True, type=datetime.fromisoformat, help="그날 포함")
    parser.add_argument("--every-minutes", type=int, default=60, help="기준 시각 간격 (기본 60 = 매 정시, 24시간)")
    args = parser.parse_args()

    config = load_screen_config(args.room)
    source = SnapshotSource(resolve_data_root(args.root), args.room, [config.camera],
                            start=args.start, end=args.end.replace(hour=23, minute=59, second=59),
                            every_minutes=args.every_minutes)
    items = []
    for bundle in source:
        frame = bundle.frames.get(config.camera)
        if frame is None:
            continue
        items.append({"date": f"{frame.captured_at:%Y-%m-%d}", "time": f"{frame.captured_at:%H:%M:%S}",
                      "file": str(frame.path), "img": to_data_uri(strip_image(frame.image, config.screens))})
        if len(items) % 100 == 0:
            print(f"사진 {len(items)}장")
    source.close()
    print()
    if not items:
        print("사진이 없습니다. --root, --start, --end 를 확인해 주세요.")
        return

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tag = f"screen_{args.room}_{args.start:%Y-%m-%d}_{args.end:%Y-%m-%d}"
    out = OUT_DIR / f"{tag}.html"
    title = f"{args.room}호 중앙 모니터 상태 정답 ({config.camera}, {len(items)}장, {args.every_minutes}분 간격)"
    out.write_text(build_html(title, tag, items), encoding="utf-8")
    print(f"HTML: {out} ({out.stat().st_size / 1e6:.0f}MB)")


def build_html(title: str, tag: str, items: list[dict]) -> str:
    criteria = "".join(f"<li><b>{html.escape(k)}</b>: {html.escape(v)}</li>" for k, v in CRITERIA)
    data = json.dumps({"tag": tag, "labels": LABELS, "items": items}, ensure_ascii=False)
    return f"""<!DOCTYPE html>
<html lang="ko"><head><meta charset="utf-8"><title>{html.escape(title)}</title>
<style>
  body {{ font-family: sans-serif; margin: 0; background: #111; color: #eee; }}
  header {{ position: sticky; top: 0; background: #1b1b1b; padding: 8px 16px; border-bottom: 1px solid #333; z-index: 2; }}
  header h1 {{ font-size: 17px; margin: 0 0 4px; }}
  header ul {{ margin: 2px 0; padding-left: 18px; font-size: 13px; color: #bbb; }}
  .bar {{ display: flex; gap: 12px; align-items: center; flex-wrap: wrap; font-size: 14px; margin-top: 4px; }}
  button.save {{ background: #2d7d46; color: #fff; border: 0; padding: 7px 14px; border-radius: 6px; cursor: pointer; }}
  main {{ padding: 12px 16px; max-width: 1440px; margin: 0 auto; }}
  .card {{ background: #1b1b1b; border: 2px solid #333; border-radius: 8px; padding: 6px; margin-bottom: 10px; }}
  .card.done {{ border-color: #2d7d46; }} .card.current {{ border-color: #e6b800; }}
  .card img {{ width: 100%; display: block; border-radius: 4px; }}
  .row {{ display: flex; gap: 8px; align-items: center; margin-top: 6px; }}
  .time {{ font-weight: bold; min-width: 170px; }}
  .row button {{ padding: 6px 12px; border: 1px solid #555; background: #222; color: #eee; border-radius: 5px; cursor: pointer; }}
  .row button.on {{ background: #e6b800; color: #111; border-color: #e6b800; font-weight: bold; }}
  .row input {{ flex: 1; background: #222; color: #eee; border: 1px solid #555; border-radius: 4px; padding: 5px; }}
</style></head>
<body>
<header>
  <h1>{html.escape(title)}</h1>
  <ul>{criteria}<li>키: 1·2·3·4 고르고 다음으로, ←/→ 이동, M 메모 칸, Esc 메모 끝내기. 고른 값은 이 브라우저에 자동 저장됩니다.</li></ul>
  <div class="bar"><span id="progress"></span><button class="save" onclick="saveCsv()">CSV 저장</button>
  <button class="save" style="background:#444" onclick="go(firstEmpty())">처음 빈 칸으로</button></div>
</header>
<main id="list"></main>
<script>
const DATA = {data};
const KEY = "screen-labels-" + DATA.tag;
const keyOf = it => it.date + " " + it.time;
let labels = {{}};
try {{ labels = JSON.parse(localStorage.getItem(KEY) || "{{}}"); }} catch (e) {{ labels = {{}}; }}
function persist() {{ try {{ localStorage.setItem(KEY, JSON.stringify(labels)); }} catch (e) {{}} }}
let current = 0;

function render() {{
  const list = document.getElementById("list");
  DATA.items.forEach((it, i) => {{
    const card = document.createElement("div");
    card.id = "card-" + i;
    const img = document.createElement("img"); img.src = it.img; img.loading = "lazy";
    img.onclick = () => go(i);
    const row = document.createElement("div"); row.className = "row";
    const time = document.createElement("span"); time.className = "time"; time.textContent = keyOf(it);
    row.appendChild(time);
    DATA.labels.forEach(([code, name], k) => {{
      const b = document.createElement("button");
      b.textContent = (k + 1) + " " + name; b.dataset.code = code;
      b.onclick = () => {{ go(i); choose(code); }};
      row.appendChild(b);
    }});
    const memo = document.createElement("input"); memo.placeholder = "메모";
    memo.value = (labels[keyOf(it)] || {{}}).memo || "";
    memo.oninput = () => setLabel(i, {{ memo: memo.value }});
    row.appendChild(memo);
    card.append(img, row);
    list.appendChild(card);
    refresh(i);
  }});
  go(firstEmpty());
}}

function refresh(i) {{
  const card = document.getElementById("card-" + i);
  const code = (labels[keyOf(DATA.items[i])] || {{}}).code;
  card.className = "card" + (code ? " done" : "") + (i === current ? " current" : "");
  card.querySelectorAll("button").forEach(b => b.className = b.dataset.code === code ? "on" : "");
}}
function setLabel(i, patch) {{
  const k = keyOf(DATA.items[i]);
  labels[k] = Object.assign({{}}, labels[k], patch);
  persist(); refresh(i); progress();
}}
function go(i) {{
  const prev = current;
  current = Math.max(0, Math.min(DATA.items.length - 1, i));
  refresh(prev); refresh(current);
  document.getElementById("card-" + current).scrollIntoView({{ block: "center" }});
}}
function choose(code) {{ setLabel(current, {{ code }}); go(current + 1); }}
function firstEmpty() {{ const i = DATA.items.findIndex(it => !(labels[keyOf(it)] || {{}}).code); return i < 0 ? 0 : i; }}
function progress() {{
  const done = DATA.items.filter(it => (labels[keyOf(it)] || {{}}).code).length;
  document.getElementById("progress").textContent = "완료 " + done + " / " + DATA.items.length;
}}

document.addEventListener("keydown", e => {{
  if (e.target.tagName === "INPUT") {{ if (e.key === "Escape") e.target.blur(); return; }}
  const n = parseInt(e.key, 10);
  if (n >= 1 && n <= DATA.labels.length) {{ choose(DATA.labels[n - 1][0]); e.preventDefault(); }}
  else if (e.key === "ArrowRight" || e.key === "ArrowDown") {{ go(current + 1); e.preventDefault(); }}
  else if (e.key === "ArrowLeft" || e.key === "ArrowUp") {{ go(current - 1); e.preventDefault(); }}
  else if (e.key === "m" || e.key === "M") {{ document.querySelector("#card-" + current + " input").focus(); e.preventDefault(); }}
}});

function csvCell(v) {{ const s = String(v ?? ""); return /[",\\n]/.test(s) ? '"' + s.replace(/"/g, '""') + '"' : s; }}
function saveCsv() {{
  const rows = [["날짜", "시각", "모니터", "메모", "파일"]];
  DATA.items.forEach(it => {{
    const l = labels[keyOf(it)] || {{}};
    rows.push([it.date, it.time, l.code || "", l.memo || "", it.file]);
  }});
  const empty = rows.slice(1).filter(r => !r[2]).length;
  if (empty > 0 && !confirm("고르지 않은 사진이 " + empty + "장 있습니다. 그래도 저장할까요?")) return;
  const csv = "\\ufeff" + rows.map(r => r.map(csvCell).join(",")).join("\\n");
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([csv], {{ type: "text/csv;charset=utf-8" }}));
  a.download = DATA.tag + ".csv"; a.click();
}}
render(); progress();
</script>
</body></html>
"""


if __name__ == "__main__":
    main()
