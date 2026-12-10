"""
강의실 상태(수업 / 자습 / 빈 강의실) 정답을 사람이 직접 매기는 화면을 만든다.

- 하루치 광각(CCTV 5) 사진을 시각 순서로 보여주고, 사진마다 상태 버튼을 누른다
- 고른 값은 브라우저에 자동 저장되고, 끝나면 "CSV 저장" 버튼으로 내려받는다
- 키보드로 빠르게 매길 수 있다: 1~4 상태 고르고 다음 사진으로, ←→ 이동, Space 크게 보기, C 인원, M 메모, N 안 매긴 사진
- 모델 결과는 보여주지 않는다. 정답을 매기는 사람이 모델 답에 끌려가지 않게 하기 위함이다

실행 (v2 폴더에서):
    uv run python make_state_labels.py --root /Volumes/T9/data --room 301 --date 2026-12-01
    open data/labels/state_301_2026-12-01.html

결과:
    data/labels/state_301_2026-12-01.html   (사진이 들어 있으므로 다른 곳에 올리거나 보내지 않는다)
    내려받은 CSV는 data/labels/ 로 옮겨 둔다 → VLM 채점에 쓴다
"""

import argparse
import base64
import html
import json
from datetime import datetime, timedelta
from pathlib import Path

import cv2

from frames import SnapshotSource

OUT_DIR = Path(__file__).resolve().parent / "data" / "labels"
THUMB_WIDTH = 960   # 광각 사진(3632x1632)을 이 너비로 줄여 넣는다. 사람 수를 알아볼 수 있는 크기
STATES = ["수업", "자습", "빈 강의실", "모름"]

# 정답 기준. 화면 맨 위에 보여주고, 라벨링 중에 기준이 흔들리지 않게 한다
CRITERIA = [
    ("수업", "지금 강의를 하고 있는 순간. 강사(또는 앞쪽 모니터)를 중심으로 여러 명이 같은 방향을 보고 있음. 앞쪽 대형 모니터에 수업 화면이 떠 있으면 근거가 됨. 끝날 시각이 지나도 강의·개인지도가 이어지면 수업"),
    ("자습", "사람은 있지만 각자 자기 일을 함 (수업처럼 한 곳을 함께 보지 않음). 시간표상 수업 시간이어도 교수 도착 전·각자 작업 중이면 자습"),
    ("빈 강의실", "사람이 보이지 않음 (가방·옷·인형만 있는 것은 빈 강의실)"),
    ("모름", "사진만으로 판단하기 어려움 → 메모에 이유를 적는다"),
]


def to_data_uri(image) -> str | None:
    height, width = image.shape[:2]
    if width > THUMB_WIDTH:
        image = cv2.resize(image, (THUMB_WIDTH, int(height * THUMB_WIDTH / width)), interpolation=cv2.INTER_AREA)
    ok, buffer = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 75])
    return "data:image/jpeg;base64," + base64.b64encode(buffer).decode() if ok else None


def main() -> None:
    parser = argparse.ArgumentParser(description="강의실 상태 정답 매기기 화면 만들기")
    parser.add_argument("--root", required=True)
    parser.add_argument("--room", default="301")
    parser.add_argument("--date", required=True, help="YYYY-MM-DD")
    parser.add_argument("--camera", default="CCTV 5", help="정답을 매길 카메라 (기본: 광각 CCTV 5)")
    args = parser.parse_args()

    start = datetime.strptime(args.date, "%Y-%m-%d")
    end = start + timedelta(days=1) - timedelta(seconds=1)
    source = SnapshotSource(args.root, args.room, [args.camera], start=start, end=end)

    items = []
    for bundle in source:
        frame = bundle.frames.get(args.camera)
        if frame is None:
            continue
        uri = to_data_uri(frame.image)
        if uri:
            items.append({"time": f"{frame.captured_at:%H:%M:%S}", "file": str(frame.path), "img": uri})

    if not items:
        print("사진이 없습니다. --root, --room, --date, --camera 를 확인해 주세요.")
        return

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / f"state_{args.room}_{args.date}.html"
    title = f"{args.room}호 {args.date} 강의실 상태 정답 ({args.camera}, {len(items)}장)"
    out.write_text(build_html(title, args.room, args.date, items), encoding="utf-8")
    print(f"사진 {len(items)}장")
    print(f"HTML: {out}")


def build_html(title: str, room: str, date: str, items: list[dict]) -> str:
    criteria = "".join(f"<li><b>{html.escape(k)}</b>: {html.escape(v)}</li>" for k, v in CRITERIA)
    # 사진 데이터는 JSON으로 넣고, 화면은 자바스크립트가 그린다
    data = json.dumps({"room": room, "date": date, "states": STATES,
                       "items": [{"time": i["time"], "file": i["file"], "img": i["img"]} for i in items]},
                      ensure_ascii=False)
    return f"""<!DOCTYPE html>
<html lang="ko"><head><meta charset="utf-8"><title>{html.escape(title)}</title>
<style>
  body {{ font-family: sans-serif; margin: 0; background: #111; color: #eee; }}
  header {{ position: sticky; top: 0; background: #1b1b1b; padding: 10px 16px; border-bottom: 1px solid #333; z-index: 2; }}
  header h1 {{ font-size: 18px; margin: 0 0 6px; }}
  header ul {{ margin: 4px 0; padding-left: 18px; font-size: 13px; color: #bbb; }}
  .bar {{ display: flex; gap: 12px; align-items: center; flex-wrap: wrap; font-size: 14px; }}
  button.save {{ background: #2d7d46; color: #fff; border: 0; padding: 8px 14px; border-radius: 6px; font-size: 14px; cursor: pointer; }}
  main {{ padding: 16px; display: grid; grid-template-columns: repeat(auto-fill, minmax(460px, 1fr)); gap: 14px; }}
  .card {{ background: #1b1b1b; border: 2px solid #333; border-radius: 8px; padding: 8px; }}
  .card.done {{ border-color: #2d7d46; }}
  .card.current {{ border-color: #e6b800; box-shadow: 0 0 0 3px #e6b800; }}
  .keys {{ font-size: 13px; color: #e6b800; }}
  .keys kbd {{ background: #333; border: 1px solid #555; border-radius: 3px; padding: 0 5px; color: #fff; }}
  .card img {{ width: 100%; display: block; border-radius: 4px; cursor: zoom-in; }}
  .time {{ font-weight: bold; margin: 6px 0; }}
  .choices {{ display: flex; gap: 6px; flex-wrap: wrap; }}
  .choices button {{ flex: 1; padding: 8px 4px; border: 1px solid #555; background: #222; color: #eee; border-radius: 5px; cursor: pointer; }}
  .choices button.on {{ background: #e6b800; color: #111; border-color: #e6b800; font-weight: bold; }}
  .extra {{ display: flex; gap: 6px; margin-top: 6px; }}
  .extra input {{ background: #222; color: #eee; border: 1px solid #555; border-radius: 4px; padding: 5px; }}
  .extra input.count {{ width: 70px; }} .extra input.memo {{ flex: 1; }}
  #zoom {{ display: none; position: fixed; inset: 0; background: rgba(0,0,0,.92); z-index: 5; cursor: zoom-out; }}
  #zoom img {{ max-width: 98vw; max-height: 96vh; margin: 2vh auto; display: block; }}
</style></head>
<body>
<header>
  <h1>{html.escape(title)}</h1>
  <ul>{criteria}<li>인원은 선택. 확실한 사람만 센다 (모니터 화면 속 사람, 옷·가방은 세지 않음)</li></ul>
  <div class="bar"><span id="progress"></span><button class="save" onclick="saveCsv()">CSV 저장</button>
  <span style="color:#999">고른 값은 이 브라우저에 자동 저장됩니다. 사진을 누르면 크게 보입니다.</span></div>
  <div class="keys">키보드: <kbd>1</kbd> 수업 <kbd>2</kbd> 자습 <kbd>3</kbd> 빈 강의실 <kbd>4</kbd> 모름 (고르면 다음 사진) ·
    <kbd>←</kbd><kbd>→</kbd> 이전/다음 · <kbd>N</kbd> 안 매긴 사진 · <kbd>Space</kbd> 크게 보기 ·
    <kbd>C</kbd> 인원 입력 <kbd>M</kbd> 메모 입력 (<kbd>Enter</kbd>·<kbd>Esc</kbd>로 빠져나옴) · <kbd>Ctrl</kbd>+<kbd>S</kbd> CSV 저장</div>
</header>
<main id="list"></main>
<div id="zoom" onclick="this.style.display='none'"><img id="zoomImg"></div>
<script>
const DATA = {data};
const KEY = "state-labels-" + DATA.room + "-" + DATA.date;   // 브라우저 자동 저장 키

// 자동 저장: 실수로 창을 닫아도 다시 열면 이어서 할 수 있게 한다 (막혀 있는 브라우저도 있어서 try로 감쌈)
let labels = {{}};
try {{ labels = JSON.parse(localStorage.getItem(KEY) || "{{}}"); }} catch (e) {{ labels = {{}}; }}
function persist() {{ try {{ localStorage.setItem(KEY, JSON.stringify(labels)); }} catch (e) {{}} }}

function render() {{
  const list = document.getElementById("list");
  DATA.items.forEach((item, i) => {{
    const label = labels[item.time] || {{}};
    const card = document.createElement("div");
    card.className = "card" + (label.state ? " done" : "");
    card.id = "card-" + i;

    const img = document.createElement("img");
    img.src = item.img; img.loading = "lazy";
    img.onclick = () => {{ document.getElementById("zoomImg").src = item.img; document.getElementById("zoom").style.display = "block"; }};

    const time = document.createElement("div");
    time.className = "time"; time.textContent = DATA.date + " " + item.time;

    const choices = document.createElement("div");
    choices.className = "choices";
    DATA.states.forEach((state, k) => {{
      const b = document.createElement("button");
      b.textContent = state; b.title = "키보드 " + (k + 1);
      if (label.state === state) b.className = "on";
      b.onclick = () => {{ setLabel(item.time, {{ state }}); refreshCard(card, item.time); }};
      choices.appendChild(b);
    }});

    const extra = document.createElement("div");
    extra.className = "extra";
    const count = document.createElement("input");
    count.className = "count"; count.type = "number"; count.min = "0"; count.placeholder = "인원";
    count.value = label.count ?? "";
    count.oninput = () => setLabel(item.time, {{ count: count.value }});
    const memo = document.createElement("input");
    memo.className = "memo"; memo.placeholder = "메모 (모름의 이유, 애매한 점)";
    memo.value = label.memo ?? "";
    memo.oninput = () => setLabel(item.time, {{ memo: memo.value }});
    extra.append(count, memo);

    card.onmousedown = () => setCurrent(i, false);   // 마우스로 만진 카드가 키보드 대상이 된다
    card.append(img, time, choices, extra);
    list.appendChild(card);
  }});
  updateProgress();
}}

function setLabel(time, patch) {{
  labels[time] = Object.assign({{}}, labels[time], patch);
  persist();
  updateProgress();
}}

function refreshCard(card, time) {{
  const state = (labels[time] || {{}}).state;
  card.className = "card" + (state ? " done" : "");
  card.querySelectorAll(".choices button").forEach(b => b.className = b.textContent === state ? "on" : "");
  if (card.id === "card-" + current) card.classList.add("current");
}}

// ---- 키보드 ----
// 지금 보고 있는 카드(current) 하나를 노란 테두리로 표시하고, 숫자키로 상태를 고르면 다음 카드로 넘어간다
let current = 0;
function setCurrent(i, scroll = true) {{
  if (i < 0 || i >= DATA.items.length) return;
  document.getElementById("card-" + current)?.classList.remove("current");
  current = i;
  const card = document.getElementById("card-" + current);
  card.classList.add("current");
  if (scroll) card.scrollIntoView({{ block: "center", behavior: "smooth" }});
}}

function nextUnlabeled(from) {{
  for (let k = 1; k <= DATA.items.length; k++) {{
    const i = (from + k) % DATA.items.length;
    if (!(labels[DATA.items[i].time] || {{}}).state) return i;
  }}
  return -1;
}}

function zoomOpen() {{ return document.getElementById("zoom").style.display === "block"; }}
function toggleZoom() {{
  const zoom = document.getElementById("zoom");
  if (zoomOpen()) {{ zoom.style.display = "none"; return; }}
  document.getElementById("zoomImg").src = DATA.items[current].img;
  zoom.style.display = "block";
}}

document.addEventListener("keydown", e => {{
  // 인원·메모 입력 중에는 글자를 입력해야 하므로 단축키를 쓰지 않는다. Enter·Esc로 빠져나온다
  if (e.target.tagName === "INPUT") {{
    if (e.key === "Enter" || e.key === "Escape") {{ e.target.blur(); e.preventDefault(); }}
    return;
  }}
  if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "s") {{ e.preventDefault(); saveCsv(); return; }}
  if (e.ctrlKey || e.metaKey || e.altKey) return;
  // 마우스로 누른 버튼에 초점이 남아 있으면 Space가 그 버튼도 누르므로 초점을 뗀다
  if (e.target.tagName === "BUTTON") e.target.blur();

  const card = document.getElementById("card-" + current);
  const item = DATA.items[current];
  const k = e.key.toLowerCase();
  if (/^[1-9]$/.test(k) && Number(k) <= DATA.states.length) {{
    setLabel(item.time, {{ state: DATA.states[Number(k) - 1] }});
    refreshCard(card, item.time);
    if (zoomOpen()) toggleZoom();
    setCurrent(Math.min(current + 1, DATA.items.length - 1));
  }} else if (k === "arrowright" || k === "arrowdown") {{
    setCurrent(current + 1); if (zoomOpen()) {{ toggleZoom(); toggleZoom(); }}
  }} else if (k === "arrowleft" || k === "arrowup") {{
    setCurrent(current - 1); if (zoomOpen()) {{ toggleZoom(); toggleZoom(); }}
  }} else if (k === "n") {{
    const i = nextUnlabeled(current);
    if (i >= 0) setCurrent(i); else alert("모든 사진을 매겼습니다. Ctrl+S로 저장하세요.");
  }} else if (k === " ") {{
    toggleZoom();
  }} else if (k === "escape") {{
    if (zoomOpen()) toggleZoom();
  }} else if (k === "c") {{
    card.querySelector("input.count").focus();
  }} else if (k === "m") {{
    card.querySelector("input.memo").focus();
  }} else {{
    return;
  }}
  e.preventDefault();   // 방향키·Space가 페이지를 스크롤하지 않게
}});

function updateProgress() {{
  const done = DATA.items.filter(it => (labels[it.time] || {{}}).state).length;
  document.getElementById("progress").textContent = "완료 " + done + " / " + DATA.items.length;
}}

function csvCell(value) {{
  const s = String(value ?? "");
  return /[",\\n]/.test(s) ? '"' + s.replace(/"/g, '""') + '"' : s;
}}

function saveCsv() {{
  const rows = [["날짜", "시각", "상태", "인원", "메모", "파일"]];
  DATA.items.forEach(it => {{
    const l = labels[it.time] || {{}};
    rows.push([DATA.date, it.time, l.state || "", l.count || "", l.memo || "", it.file]);
  }});
  const empty = rows.length - 1 - rows.slice(1).filter(r => r[2]).length;
  if (empty > 0 && !window.confirm("상태를 고르지 않은 사진이 " + empty + "장 있습니다. 그래도 저장할까요?")) return;
  const csv = "\\ufeff" + rows.map(r => r.map(csvCell).join(",")).join("\\n");   // 엑셀에서 한글이 안 깨지게 BOM
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([csv], {{ type: "text/csv;charset=utf-8" }}));
  a.download = "state_" + DATA.room + "_" + DATA.date + ".csv";
  a.click();
}}

render();
setCurrent(Math.max(0, nextUnlabeled(-1)), true);   // 이어서 할 때 첫 번째 안 매긴 사진부터
</script>
</body></html>
"""


if __name__ == "__main__":
    main()