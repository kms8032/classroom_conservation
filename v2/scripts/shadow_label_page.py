"""
그림자 운영 검증 정답을 브라우저에서 키보드로 매기는 화면 만들기 (make_count_sheet --shadow 결과 폴더용).

엑셀보다 빠르게: 사진을 크게 띄우고 숫자키·단축키로 인원/ROI 밖/조명을 넣는다.
- 사진은 html에 넣지 않고 같은 폴더의 images/를 상대 경로로 부른다 (201묶음 93MB를 base64로 넣으면 브라우저가 느려짐)
  → html과 images 폴더를 같이 두어야 한다. 학생 사진을 부르므로 커밋하지 않는다 (data/labels/*.html은 .gitignore)
- 입력은 브라우저(localStorage)에 바로 저장된다. Ctrl+S로 CSV를 내려받아 채점에 쓴다
- CSV 칸 이름은 검증정답지.xlsx와 같다 → scripts.shadow_verify_eval --sheet <CSV> 로 그대로 채점

실행 (v2 폴더에서):
    uv run python -m scripts.shadow_label_page --dir data/labels/shadow_304_2026-12-15_2026-12-18
"""

import argparse
import json
from pathlib import Path

import openpyxl

PAGE = r"""<!DOCTYPE html>
<html lang="ko"><head><meta charset="utf-8"><title>그림자 운영 검증 __TITLE__</title>
<style>
 body { margin:0; font-family: sans-serif; background:#1e1e1e; color:#eee; }
 #top { display:flex; gap:16px; align-items:center; padding:6px 12px; background:#2b2b2b; flex-wrap:wrap; }
 #top b { font-size:20px; }
 #wrap { display:flex; }
 #imgbox { flex:1; text-align:center; }
 #img { max-width:100%; max-height:calc(100vh - 90px); cursor:zoom-in; }
 #img.full { max-width:none; max-height:none; cursor:zoom-out; }
 #panel { width:300px; padding:12px; background:#252525; font-size:15px; }
 .field { margin:10px 0 16px; }
 .val { font-size:34px; font-weight:bold; color:#7fd; min-width:50px; display:inline-block; }
 .on { background:#3a6; } .btn { display:inline-block; padding:6px 10px; margin:2px; border:1px solid #666; border-radius:4px; cursor:pointer; }
 #bar { display:flex; flex-wrap:wrap; gap:2px; padding:4px 12px; background:#2b2b2b; }
 #bar span { width:9px; height:14px; background:#555; cursor:pointer; }
 #bar span.done { background:#3a6; } #bar span.part { background:#c93; } #bar span.cur { outline:2px solid #fff; }
 .warn { color:#f96; } .dim { color:#999; font-size:13px; } kbd { background:#444; padding:1px 5px; border-radius:3px; }
 input[type=text] { width:100%; box-sizing:border-box; background:#333; color:#eee; border:1px solid #666; padding:4px; }
</style></head><body>
<div id="top">
 <b id="when"></b><span id="pos"></span><span id="missing" class="warn"></span><span id="yolo" class="dim"></span>
 <span id="saved" class="dim"></span>
 <span style="margin-left:auto" class="btn" onclick="saveCsv()">CSV 저장 (Ctrl+S)</span>
 <label class="btn">CSV 불러오기<input type="file" accept=".csv" style="display:none" onchange="loadCsv(this.files[0])"></label>
</div>
<div id="bar"></div>
<div id="wrap">
 <div id="imgbox"><img id="img" onclick="this.classList.toggle('full')"></div>
 <div id="panel">
  <div class="field">인원 (좌석 ROI 안)<br><span class="val" id="seated">-</span>
   <div class="dim">숫자키 <kbd>0</kbd>~<kbd>9</kbd> (빨리 두 번 누르면 두 자리), <kbd>Backspace</kbd> 지우기</div></div>
  <div class="field">ROI 밖 사람<br><span class="val" id="outside">-</span>
   <span class="btn" onclick="bump(-1)">− <kbd>Z</kbd></span><span class="btn" onclick="bump(1)">+ <kbd>A</kbd></span>
   <div class="dim">인원을 넣으면 0으로 시작</div></div>
  <div class="field">조명<br>
   <span class="btn" id="l-켜짐" onclick="setLight('켜짐')">켜짐 <kbd>Q</kbd></span>
   <span class="btn" id="l-꺼짐" onclick="setLight('꺼짐')">꺼짐 <kbd>W</kbd></span>
   <span class="btn" id="l-모름" onclick="setLight('모름')">모름 <kbd>E</kbd></span></div>
  <div class="field">메모<br><input type="text" id="memo" placeholder="+1 애매, 빠짐 때문에 불확실 …"></div>
  <div class="dim" style="line-height:1.9">
   <kbd>Enter</kbd> / <kbd>→</kbd> 다음 · <kbd>←</kbd> 이전<br>
   <kbd>Space</kbd> 앞 묶음과 같게 하고 다음 (빈 밤 시간에 편함)<br>
   <kbd>N</kbd> 다음 빈 묶음 · 사진 클릭 = 원본 크기<br>
   위 칸 색: 초록 다 채움 · 주황 일부 · 회색 비어 있음</div>
  <hr><div class="dim" style="line-height:1.6">
   <b>기준</b><br>
   · 인원: 빨간 선 좌석 ROI 안 사람 (몸 가운데가 선 안). 같은 사람이 두 카메라에 보이면 1명<br>
   · ROI 밖: 통로·창가 책상·출입구 등 강의실 안 나머지 사람. 유리 밖 복도·화면 속 사람은 빼기<br>
   · 조명: 천장 조명 기준. 흑백(적외선) 사진 = 꺼짐. 햇빛·복도 불빛·모니터 빛만이면 꺼짐<br>
   · 초록 상자 = YOLO가 센 것, 주황 = 자신 없는 후보. 참고만 하고 상자 없는 사람을 먼저 찾기</div>
 </div>
</div>
<script>
const DATA = __DATA__;
const KEY = "shadow_verify_" + DATA.name;
let labels = {};
try { labels = JSON.parse(localStorage.getItem(KEY) || "{}"); } catch (e) { labels = {}; }
let i = 0, typedAt = 0;
const rows = DATA.rows;
function cur() { return labels[rows[i].image] || (labels[rows[i].image] = {seated:null, outside:null, light:null, memo:""}); }
function persist() {
  try { localStorage.setItem(KEY, JSON.stringify(labels)); document.getElementById("saved").textContent = "브라우저에 저장됨"; }
  catch (e) { document.getElementById("saved").textContent = "브라우저 저장 실패 — CSV로 저장하세요"; }
}
function state(r) {
  const l = labels[r.image];
  if (!l || (l.seated === null && l.light === null)) return "";
  return (l.seated !== null && l.outside !== null && l.light) ? "done" : "part";
}
function buildBar() {
  const bar = document.getElementById("bar"); bar.innerHTML = "";
  rows.forEach((r, k) => { const s = document.createElement("span"); s.title = r.captured_at; s.onclick = () => go(k); bar.appendChild(s); });
}
function render() {
  const r = rows[i], l = cur();
  document.getElementById("img").src = "images/" + r.image;
  document.getElementById("img").classList.remove("full");
  document.getElementById("when").textContent = r.captured_at;
  document.getElementById("pos").textContent = (i + 1) + " / " + rows.length + " · 완료 " + rows.filter(x => state(x) === "done").length;
  document.getElementById("missing").textContent = r.missing ? "빠진 카메라: " + r.missing : "";
  document.getElementById("yolo").textContent = r.boxes === "없음" ? "(이 묶음은 상자 없이 만든 것)" : "";
  document.getElementById("seated").textContent = l.seated ?? "-";
  document.getElementById("outside").textContent = l.outside ?? "-";
  ["켜짐", "꺼짐", "모름"].forEach(v => document.getElementById("l-" + v).classList.toggle("on", l.light === v));
  document.getElementById("memo").value = l.memo || "";
  [...document.getElementById("bar").children].forEach((s, k) => { s.className = state(rows[k]) + (k === i ? " cur" : ""); });
}
function go(k) { i = Math.max(0, Math.min(rows.length - 1, k)); render(); }
function digit(d) {
  const l = cur(), now = Date.now();
  l.seated = (now - typedAt < 700 && l.seated !== null && l.seated < 10) ? l.seated * 10 + d : d;
  typedAt = now;
  if (l.outside === null) l.outside = 0;
  persist(); render();
}
function bump(n) { const l = cur(); l.outside = Math.max(0, (l.outside ?? 0) + n); persist(); render(); }
function setLight(v) { cur().light = v; persist(); render(); }
function copyPrev() {
  if (i === 0) return;
  const p = labels[rows[i - 1].image]; if (!p) return;
  const l = cur(); l.seated = p.seated; l.outside = p.outside; l.light = p.light;
  persist(); go(i + 1);
}
function nextEmpty() { for (let k = i + 1; k < rows.length; k++) if (state(rows[k]) !== "done") return go(k); }
document.getElementById("memo").addEventListener("input", e => { cur().memo = e.target.value; persist(); });
document.addEventListener("keydown", e => {
  if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "s") { e.preventDefault(); saveCsv(); return; }
  if (e.target.id === "memo") { if (e.key === "Enter" || e.key === "Escape") e.target.blur(); return; }
  if (e.ctrlKey || e.metaKey || e.altKey) return;
  const k = e.key.toLowerCase();
  if (/^[0-9]$/.test(e.key)) digit(+e.key);
  else if (e.key === "Backspace") { const l = cur(); l.seated = null; l.outside = null; persist(); render(); }
  else if (k === "a" || k === "ㅁ") bump(1);
  else if (k === "z" || k === "ㅋ") bump(-1);
  else if (k === "q" || k === "ㅂ") setLight("켜짐");
  else if (k === "w" || k === "ㅈ") setLight("꺼짐");
  else if (k === "e" || k === "ㄷ") setLight("모름");
  else if (k === "n" || k === "ㅜ") nextEmpty();
  else if (e.key === "Enter" || e.key === "ArrowRight") go(i + 1);
  else if (e.key === "ArrowLeft") go(i - 1);
  else if (e.key === " ") { e.preventDefault(); copyPrev(); }
  else return;
  e.preventDefault();
});
const HEAD = ["날짜", "시각", "사진", "인원", "ROI 밖", "조명", "빠진 카메라", "메모", "촬영시각"];
function q(v) { v = (v ?? "") + ""; return /[",\n]/.test(v) ? '"' + v.replace(/"/g, '""') + '"' : v; }
function saveCsv() {
  const lines = [HEAD.join(",")];
  rows.forEach(r => { const l = labels[r.image] || {};
    lines.push([r.captured_at.slice(0, 10), r.captured_at.slice(11, 16), r.image, l.seated, l.outside, l.light, r.missing, l.memo, r.captured_at].map(q).join(",")); });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob(["﻿" + lines.join("\n")], {type: "text/csv;charset=utf-8"}));
  a.download = "검증정답_" + DATA.name + ".csv"; a.click();
}
function parseCsv(text) {   // 따옴표 안 쉼표까지 처리하는 작은 CSV 읽기
  const out = []; let row = [], f = "", inq = false;
  for (let k = 0; k < text.length; k++) { const c = text[k];
    if (inq) { if (c === '"' && text[k + 1] === '"') { f += '"'; k++; } else if (c === '"') inq = false; else f += c; }
    else if (c === '"') inq = true; else if (c === ",") { row.push(f); f = ""; }
    else if (c === "\n") { row.push(f); out.push(row); row = []; f = ""; } else if (c !== "\r") f += c; }
  if (f || row.length) { row.push(f); out.push(row); }
  return out;
}
function loadCsv(file) {
  file.text().then(t => { const [head, ...body] = parseCsv(t.replace(/^﻿/, "")); const ix = n => head.indexOf(n);
    body.forEach(c => { if (!c[ix("사진")]) return; const num = v => v === "" || v === undefined ? null : +v;
      labels[c[ix("사진")]] = {seated: num(c[ix("인원")]), outside: num(c[ix("ROI 밖")]), light: c[ix("조명")] || null, memo: c[ix("메모")] || ""}; });
    persist(); render(); });
}
buildBar(); go(Math.max(0, rows.findIndex(r => state(r) !== "done")));
</script></body></html>
"""


def main() -> None:
    parser = argparse.ArgumentParser(description="그림자 운영 검증 정답 화면(html) 만들기")
    parser.add_argument("--dir", required=True, type=Path, help="make_count_sheet --shadow 결과 폴더")
    args = parser.parse_args()

    ws = openpyxl.load_workbook(args.dir / "검증정답지.xlsx")["정답"]
    head = [c.value for c in ws[1]]
    rows = []
    for values in ws.iter_rows(min_row=2, values_only=True):
        r = dict(zip(head, values))
        rows.append({"image": r["사진"], "captured_at": str(r["촬영시각"]), "missing": r["빠진 카메라"] or "",
                     "boxes": r["상자"]})
    data = {"name": args.dir.name, "rows": rows}
    out = args.dir / "검증정답.html"
    out.write_text(PAGE.replace("__TITLE__", args.dir.name).replace("__DATA__", json.dumps(data, ensure_ascii=False)),
                   encoding="utf-8")
    print(f"{len(rows)}묶음 → {out}")


if __name__ == "__main__":
    main()
