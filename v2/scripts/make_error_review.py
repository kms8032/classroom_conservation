"""
기능 7 시험 279장 중 "누군가 틀린" 사진만 모아 사람이 다시 보는 화면을 만든다.

왜: 파인튜닝 두 번째 학습이 시험에서 범용보다 낮았다 (89.2% < 90.3%). 다음에 무엇을 바꿀지(힌트, 프롬프트 기준,
    정답 기준)는 틀린 사진을 사람이 보고 "정답이 맞았나 / 무엇을 보면 맞힐 수 있었나"를 적어야 정할 수 있다.

- 대상: 규칙(T±M+Z), 범용 2B, 파인튜닝 모델 중 하나라도 틀린 시험 사진
- 사진마다: 정답, 세 방법의 답, 힌트(시간표·모니터·교탁복도), 10분 전·후 사진과 그 정답 (전환 순간인지 보려고)
- 사람이 적는 것: 정답 확인(맞음 / 고칠 정답), 판단 단서 메모 → 브라우저에 자동 저장, "CSV 저장"으로 내려받기
- 규칙 답은 scripts/class_rule_monitor_eval.rules를 그대로 쓴다 (채점과 같은 계산)

실행 (v2 폴더에서):
    uv run python -m scripts.make_error_review
결과: data/labels/error_review_301_test.html (사진이 들어 있으므로 다른 곳에 올리거나 보내지 않는다, 커밋 안 됨)
"""

import argparse
import base64
import csv
import html
import json
from pathlib import Path

import cv2

from scripts.class_rule_monitor_eval import rules

V2 = Path(__file__).resolve().parent.parent
ROOT = V2.parent
RESULTS = ROOT / "finetune" / "results" / "class_state"
LABELS = V2 / "data" / "labels"
MAIN_WIDTH = 1280    # 틀린 사진은 크게 (교탁의 사람을 알아볼 수 있게)
SIDE_WIDTH = 560     # 10분 전·후 사진은 작게


def read_rows(path: Path) -> dict[str, dict]:
    with open(path, encoding="utf-8-sig") as f:
        return {f"{r['날짜']} {r['시각']}": r for r in csv.DictReader(f)}


def to_uri(path: str, width: int) -> str | None:
    image = cv2.imread(path)
    if image is None:
        return None
    h, w = image.shape[:2]
    if w > width:
        image = cv2.resize(image, (width, int(h * width / w)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 78])
    return "data:image/jpeg;base64," + base64.b64encode(buf).decode() if ok else None


def neighbors(day: str, time: str) -> tuple[dict | None, dict | None]:
    """같은 날 정답 CSV에서 바로 앞·뒤 사진 (보통 10분 간격)."""
    with open(LABELS / f"state_301_{day}.csv", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    for i, r in enumerate(rows):
        if r["시각"] == time:
            return (rows[i - 1] if i > 0 else None), (rows[i + 1] if i + 1 < len(rows) else None)
    return None, None


def main() -> None:
    parser = argparse.ArgumentParser(description="기능 7 시험 오답 다시 보기 화면")
    parser.add_argument("--base", default="Qwen_Qwen3.5-2B_4bit_test.csv")
    parser.add_argument("--tuned", default="Qwen_Qwen3.5-2B_4bit_r8_lr5e-5_ep1_best_test.csv")
    args = parser.parse_args()

    base, tuned = read_rows(RESULTS / args.base), read_rows(RESULTS / args.tuned)
    images = {}
    with open(ROOT / "finetune" / "data" / "class_state" / "test.jsonl", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            images[f"{r['date']} {r['time']}"] = r["image"]

    items, wrong = [], {"규칙": 0, "범용": 0, "학습": 0}
    for key, t in sorted(tuned.items()):
        in_tt = t["시간표힌트"] == "True"
        rule = "수업" if rules(in_tt, t["모니터힌트"], int(t["교탁복도"]))["T±M+Z"] else "자습"
        answers = {"규칙": rule, "범용": base[key]["예측"], "학습": t["예측"]}
        for name, a in answers.items():
            wrong[name] += a != t["정답"]
        if all(a == t["정답"] for a in answers.values()):
            continue
        prev, nxt = neighbors(t["날짜"], t["시각"])
        items.append({
            "key": key, "date": t["날짜"], "time": t["시각"], "label": t["정답"], "answers": answers,
            "hints": {"시간표": "수업 시간" if in_tt else "수업 없음", "모니터": t["모니터힌트"], "교탁·복도": t["교탁복도"]},
            "img": to_uri(images[key], MAIN_WIDTH),
            "prev": prev and {"time": prev["시각"], "label": prev["상태"], "img": to_uri(prev["파일"], SIDE_WIDTH)},
            "next": nxt and {"time": nxt["시각"], "label": nxt["상태"], "img": to_uri(nxt["파일"], SIDE_WIDTH)},
        })
    print(f"시험 {len(tuned)}장 중 오답: {wrong} → 한 방법이라도 틀린 사진 {len(items)}장")

    out = LABELS / "error_review_301_test.html"
    out.write_text(build_html(items, wrong, len(tuned)), encoding="utf-8")
    print(out)


def build_html(items: list[dict], wrong: dict, total: int) -> str:
    data = json.dumps(items, ensure_ascii=False)
    summary = " · ".join(f"{k} 오답 {v}장" for k, v in wrong.items())
    return f"""<!DOCTYPE html>
<html lang="ko"><head><meta charset="utf-8"><title>기능 7 시험 오답 다시 보기 ({len(items)}장)</title>
<style>
body {{ font-family: sans-serif; margin: 0; background: #f4f4f4; color: #222; }}
header {{ position: sticky; top: 0; background: #fff; padding: 10px 16px; border-bottom: 1px solid #ccc; z-index: 5; }}
header h1 {{ font-size: 18px; margin: 0 0 4px; }}
header .help {{ font-size: 13px; color: #555; }}
button.save {{ float: right; padding: 6px 14px; font-size: 14px; }}
.card {{ background: #fff; margin: 14px 16px; padding: 12px 14px; border-radius: 6px; border: 2px solid transparent; }}
.card.done {{ border-color: #4a8; }}
.head {{ font-size: 16px; margin-bottom: 6px; }}
.ans span {{ display: inline-block; margin-right: 10px; padding: 2px 8px; border-radius: 4px; font-size: 14px; }}
.ok {{ background: #dfd; }} .ng {{ background: #fdd; font-weight: bold; }}
.hint {{ font-size: 13px; color: #444; margin: 4px 0 8px; }}
.main img {{ width: 100%; max-width: 1280px; cursor: zoom-in; }}
.side {{ display: flex; gap: 10px; margin-top: 6px; }}
.side figure {{ margin: 0; font-size: 13px; color: #555; }}
.side img {{ width: 100%; max-width: 560px; }}
.form {{ margin-top: 8px; font-size: 14px; }}
.form label {{ margin-right: 12px; }}
.form textarea {{ width: 100%; height: 48px; margin-top: 6px; font-size: 14px; }}
</style></head><body>
<header>
  <button class="save" onclick="saveCsv()">CSV 저장</button>
  <h1>기능 7 시험 오답 다시 보기 — {len(items)}장 (시험 {total}장 중 한 방법이라도 틀린 사진)</h1>
  <div class="help">{html.escape(summary)} · 사진마다 ① 정답이 맞는지 고르고 ② 무엇을 보면 맞힐 수 있었는지 적어 주세요.
  고른 값은 브라우저에 자동 저장됩니다. <span id="progress"></span></div>
</header>
<div id="list"></div>
<script>
const ITEMS = {data};
const KEY = "error_review_301_test";
let notes = {{}};
try {{ notes = JSON.parse(localStorage.getItem(KEY) || "{{}}"); }} catch (e) {{ notes = {{}}; }}
function persist() {{ try {{ localStorage.setItem(KEY, JSON.stringify(notes)); }} catch (e) {{}} updateProgress(); }}
function esc(s) {{ return String(s ?? "").replace(/[&<>"]/g, c => ({{"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}}[c])); }}
const CHOICES = [["맞음", "정답 맞음"], ["수업", "정답 틀림 → 수업"], ["자습", "정답 틀림 → 자습"], ["모름", "사진만으론 판단 불가"]];
function render() {{
  const list = document.getElementById("list");
  list.innerHTML = ITEMS.map((it, i) => {{
    const n = notes[it.key] || {{}};
    const ans = Object.entries(it.answers).map(([k, v]) =>
      `<span class="${{v === it.label ? "ok" : "ng"}}">${{k}}: ${{v}}</span>`).join("");
    const side = (s, name) => s ? `<figure><img src="${{s.img}}"><figcaption>${{name}} ${{s.time}} · 정답 ${{esc(s.label)}}</figcaption></figure>` : "";
    const radios = CHOICES.map(([v, t]) =>
      `<label><input type="radio" name="c${{i}}" value="${{v}}" ${{n.check === v ? "checked" : ""}} onchange="setCheck(${{i}}, this.value)"> ${{t}}</label>`).join("");
    return `<div class="card ${{n.check ? "done" : ""}}" id="card${{i}}">
      <div class="head"><b>${{i + 1}}/${{ITEMS.length}}</b> · ${{it.date}} ${{it.time}} · 정답 <b>${{esc(it.label)}}</b></div>
      <div class="ans">${{ans}}</div>
      <div class="hint">힌트 — 시간표: ${{it.hints["시간표"]}} · 모니터: ${{it.hints["모니터"]}} · 교탁·복도 인원: ${{it.hints["교탁·복도"]}}</div>
      <div class="main"><img src="${{it.img}}" onclick="window.open(this.src)"></div>
      <div class="side">${{side(it.prev, "10분 전")}}${{side(it.next, "10분 뒤")}}</div>
      <div class="form">${{radios}}
        <textarea placeholder="무엇을 보면 맞힐 수 있었나요? (예: 교수님이 앞에 서 있음, 쉬는 시간, 시작 직전 등)"
          oninput="setMemo(${{i}}, this.value)">${{esc(n.memo)}}</textarea></div>
    </div>`;
  }}).join("");
  updateProgress();
}}
function setCheck(i, v) {{ const k = ITEMS[i].key; notes[k] = {{...(notes[k] || {{}}), check: v}};
  document.getElementById("card" + i).classList.add("done"); persist(); }}
function setMemo(i, v) {{ const k = ITEMS[i].key; notes[k] = {{...(notes[k] || {{}}), memo: v}}; persist(); }}
function updateProgress() {{ const done = ITEMS.filter(it => (notes[it.key] || {{}}).check).length;
  document.getElementById("progress").textContent = `· 확인 ${{done}}/${{ITEMS.length}}`; }}
function saveCsv() {{
  const q = s => '"' + String(s ?? "").replace(/"/g, '""') + '"';
  const lines = ["날짜,시각,정답,규칙,범용,학습,시간표,모니터,교탁복도,확인,메모"];
  for (const it of ITEMS) {{
    const n = notes[it.key] || {{}};
    lines.push([it.date, it.time, it.label, it.answers["규칙"], it.answers["범용"], it.answers["학습"],
      it.hints["시간표"], it.hints["모니터"], it.hints["교탁·복도"], n.check || "", n.memo].map(q).join(","));
  }}
  const blob = new Blob(["\\ufeff" + lines.join("\\n")], {{type: "text/csv"}});
  const a = document.createElement("a"); a.href = URL.createObjectURL(blob);
  a.download = "error_review_301_test.csv"; a.click();
}}
render();
</script></body></html>"""


if __name__ == "__main__":
    main()
