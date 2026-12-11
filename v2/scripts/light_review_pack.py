"""
check_light.py가 만든 CSV → 맥북에서 검토할 수 있는 폴더 하나 (축소 사진 + 검토 화면).

왜 따로 만드나:
- check_light.py의 HTML은 원본 경로(/mnt/d/...)를 가리켜서 SSH로 접속한 맥북에서는 사진이 안 보인다.
- 원본(1920x1080, 수백 장)을 통째로 옮기는 대신, 조명 판단에 충분한 크기로 줄여 폴더 하나에 담는다.

만드는 것 (v2/data/light/review_<CSV 이름>/, 학생이 찍혀 있어 커밋하지 않음):
  thumbs/<날짜>_<시각>.jpg   축소 사진
  index.html                 검토 화면. 카드마다 [켜짐][꺼짐][모름] 버튼, 고친 결과를 CSV로 내려받기
  <원래 CSV 이름>.csv        원본 CSV 사본 (검토 화면이 처음 정답 값으로 쓴다)

검토 흐름:
  1. 3050에서 이 스크립트 실행
  2. 맥북으로 폴더 복사: rsync -av <3050 접속 이름>:<이 폴더 경로> ~/Desktop/
  3. 맥북에서 index.html을 브라우저로 열고 검토 → "CSV 내려받기"
  4. 내려받은 CSV를 3050의 v2/data/light/로 다시 복사 → evaluate_light.py로 채점

실행 (v2 폴더에서):
    uv run python -m scripts.light_review_pack data/light/light_301_2026-11-30_2026-12-04.csv
"""

import argparse
import csv
import html
import json
import shutil
from pathlib import Path

import cv2

THUMB_WIDTH = 800   # 조명(바닥·책상 밝기)을 눈으로 구분하기에 충분하고, 600여 장이면 50MB 안팎
JPEG_QUALITY = 80


def make_thumb(src: str, dst: Path) -> bool:
    """원본 → 축소 사진. 이미 있으면 다시 만들지 않는다 (중간에 끊겨도 이어서 만들 수 있게)."""
    if dst.exists():
        return True
    image = cv2.imread(src)
    if image is None:
        return False
    height = round(image.shape[0] * THUMB_WIDTH / image.shape[1])
    small = cv2.resize(image, (THUMB_WIDTH, height), interpolation=cv2.INTER_AREA)
    return cv2.imwrite(str(dst), small, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])


def main() -> None:
    parser = argparse.ArgumentParser(description="조명 검토용 축소 사진 폴더 만들기")
    parser.add_argument("csv", help="check_light.py 결과 CSV")
    args = parser.parse_args()

    csv_path = Path(args.csv)
    with open(csv_path, encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        fields = reader.fieldnames
        rows = list(reader)

    out_dir = csv_path.parent / f"review_{csv_path.stem}"
    thumb_dir = out_dir / "thumbs"
    thumb_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(csv_path, out_dir / csv_path.name)

    failed = 0
    for i, row in enumerate(rows, start=1):
        name = f'{row["날짜"]}_{row["시각"].replace(":", "-")}.jpg'
        ok = bool(row["파일"]) and make_thumb(row["파일"], thumb_dir / name)
        row["_thumb"] = f"thumbs/{name}" if ok else ""
        failed += not ok
        if i % 100 == 0:
            print(f"  {i}/{len(rows)}")

    title = f"조명 정답 검토 — {csv_path.stem}"
    page = (PAGE
            .replace("__TITLE__", html.escape(title))
            .replace("__CSV_NAME__", json.dumps(csv_path.stem + "_검토.csv"))
            .replace("__FIELDS__", json.dumps(fields, ensure_ascii=False))
            .replace("__ROWS__", json.dumps(rows, ensure_ascii=False))
            # 같은 CSV를 다시 만들면 이전 검토 진행분과 섞이지 않게 저장 키에 이름을 넣는다
            .replace("__STORE_KEY__", json.dumps("light-review:" + csv_path.stem)))
    (out_dir / "index.html").write_text(page, encoding="utf-8")

    size_mb = sum(p.stat().st_size for p in thumb_dir.iterdir()) / 1e6
    print(f"{len(rows)}장 (사진 못 읽음 {failed}) · 축소 사진 {size_mb:.0f}MB → {out_dir}")


# 검토 화면. 외부 라이브러리 없이 파일 하나로 열리게 한다 (맥북에서 더블클릭으로 열기).
# 진행 중인 검토는 브라우저 localStorage에 저장된다 → 창을 닫았다 열어도 이어서 할 수 있다.
PAGE = """<!DOCTYPE html><html><head><meta charset="utf-8"><title>__TITLE__</title><style>
body { font-family: -apple-system, sans-serif; margin: 0; background: #111; color: #eee; }
header { position: sticky; top: 0; background: #222; padding: 10px 16px; z-index: 1; display: flex; gap: 12px; align-items: center; flex-wrap: wrap; }
header button, header select { font-size: 14px; padding: 4px 10px; }
.grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(360px, 1fr)); gap: 10px; padding: 12px 16px; }
.card { border: 4px solid #555; border-radius: 6px; padding: 4px; font-size: 13px; }
.card img { width: 100%; display: block; cursor: zoom-in; }
.card.ans-켜짐 { border-color: #e6b800; } .card.ans-꺼짐 { border-color: #3a6ea5; } .card.ans-모름 { border-color: #a33; }
.card.changed { outline: 3px dashed #f0f; }
.meta { margin: 4px 0; color: #bbb; } .meta b { color: #fff; }
.btns button { font-size: 14px; padding: 4px 12px; margin-right: 4px; background: #333; color: #eee; border: 1px solid #666; border-radius: 4px; }
.btns button.sel { background: #eee; color: #111; font-weight: bold; }
h2 { margin: 16px 16px 0; font-size: 16px; }
#zoom { display: none; position: fixed; inset: 0; background: rgba(0,0,0,.9); z-index: 2; }
#zoom img { max-width: 100%; max-height: 100%; margin: auto; display: block; }
.card.cur { box-shadow: 0 0 0 4px #fff; }
#zoominfo { position: fixed; left: 16px; bottom: 16px; font-size: 22px; background: rgba(0,0,0,.7); padding: 8px 14px; border-radius: 6px; }
#keys { background: #2a2a2a; padding: 6px 16px; font-size: 13px; color: #ccc; }
#keys kbd { background: #444; border-radius: 3px; padding: 1px 6px; color: #fff; }
</style></head><body>
<header>
  <b>__TITLE__</b>
  <label>보기 <select id="filter">
    <option value="all">전체</option><option value="color">컬러만</option><option value="ir">적외선만</option>
    <option value="near">기준값 ±1 이내</option><option value="changed">고친 것만</option></select></label>
  <span id="count"></span>
  <button id="download">CSV 내려받기</button>
  <button id="reset">처음 값으로 되돌리기</button>
  <span style="color:#aaa">테두리 = 지금 정답 (노랑 켜짐 · 파랑 꺼짐 · 빨강 모름) · 분홍 점선 = 판정과 다르게 고침 · 사진 클릭 = 크게 보기</span>
</header>
<div id="keys">키보드: <kbd>1</kbd> 켜짐 · <kbd>2</kbd> 꺼짐 · <kbd>3</kbd> 모름 (누르면 다음 장으로) · <kbd>→</kbd>/<kbd>Space</kbd> 다음 · <kbd>←</kbd> 이전 · <kbd>Enter</kbd> 크게 보기 켜기/끄기 (크게 본 채로 1·2·3 계속 가능) · <kbd>Esc</kbd> 닫기 · 흰 테두리 = 지금 고를 사진</div>
<div id="list"></div>
<div id="zoom"><img><div id="zoominfo"></div></div>
<script>
const FIELDS = __FIELDS__, ROWS = __ROWS__, CSV_NAME = __CSV_NAME__, KEY = __STORE_KEY__;
const saved = JSON.parse(localStorage.getItem(KEY) || "{}");   // 행 번호 → 고친 정답
const answer = i => saved[i] ?? ROWS[i]["정답"];
const near = r => r["차이"] !== "" && Math.abs(parseFloat(r["차이"])) <= 1;

function render() {
  const f = document.getElementById("filter").value;
  const list = document.getElementById("list");
  list.innerHTML = "";
  let shown = 0, lastDate = null, grid = null;
  cards = [];
  ROWS.forEach((r, i) => {
    const ir = r["적외선"] === "예";
    if ((f === "color" && ir) || (f === "ir" && !ir) || (f === "near" && !near(r)) ||
        (f === "changed" && answer(i) === r["판정"])) return;
    if (r["날짜"] !== lastDate) {   // 날짜마다 제목
      lastDate = r["날짜"];
      list.insertAdjacentHTML("beforeend", `<h2>${lastDate}</h2>`);
      grid = document.createElement("div"); grid.className = "grid"; list.appendChild(grid);
    }
    shown++;
    const a = answer(i);
    const detail = ir ? "적외선" : `${r["지표"]} ${r["값"]} (기준 ${r["기준값"]})`;
    const card = document.createElement("div");
    card.className = `card ans-${a}` + (a !== r["판정"] ? " changed" : "");
    card.innerHTML = (r._thumb ? `<img loading="lazy" src="${r._thumb}">` : "<i>사진 없음</i>") +
      `<div class="meta"><b>${r["시각"].slice(0,5)}</b> · 판정 ${r["판정"]} · ${detail}</div>` +
      `<div class="btns">` + ["켜짐","꺼짐","모름"].map(v =>
        `<button class="${v === a ? "sel" : ""}" data-v="${v}">${v}</button>`).join("") + `</div>`;
    card.querySelectorAll("button").forEach(b => b.onclick = () => {
      saved[i] = b.dataset.v; localStorage.setItem(KEY, JSON.stringify(saved)); render1(card, i);
      setCur(cards.findIndex(c => c.i === i), false);
    });
    const img = card.querySelector("img");
    if (img) img.onclick = () => { setCur(cards.findIndex(c => c.i === i), false); showZoom(); };
    grid.appendChild(card);
    cards.push({card, i});
  });
  updateCount(shown);
  setCur(Math.min(cur, cards.length - 1), false);
}

// ── 키보드 검토 ──
// e.code(키 위치)를 쓴다: 한글 입력 상태에서도 1·2·3·방향키가 같게 동작하게.
let cards = [], cur = 0;
const zoom = document.getElementById("zoom");
function setCur(k, scroll = true) {
  if (!cards.length || k < 0) return;
  k = Math.max(0, Math.min(k, cards.length - 1));
  cards[cur]?.card.classList.remove("cur");
  cur = k;
  const {card, i} = cards[cur];
  card.classList.add("cur");
  if (scroll) card.scrollIntoView({block: "center"});
  if (zoom.style.display === "flex") showZoom();
}
function showZoom() {
  const {card, i} = cards[cur];
  const img = card.querySelector("img");
  if (!img) return;
  zoom.querySelector("img").src = img.src;
  const r = ROWS[i];
  document.getElementById("zoominfo").textContent =
    `${cur + 1}/${cards.length} · ${r["날짜"]} ${r["시각"].slice(0,5)} · 지금 정답: ${answer(i)} (판정 ${r["판정"]})`;
  zoom.style.display = "flex";
}
function choose(v) {
  const {card, i} = cards[cur];
  saved[i] = v; localStorage.setItem(KEY, JSON.stringify(saved)); render1(card, i);
  setCur(cur + 1);
}
document.addEventListener("keydown", e => {
  if (e.target.tagName === "SELECT" || e.metaKey || e.ctrlKey || e.altKey) return;
  const act = {
    Digit1: () => choose("켜짐"), Numpad1: () => choose("켜짐"),
    Digit2: () => choose("꺼짐"), Numpad2: () => choose("꺼짐"),
    Digit3: () => choose("모름"), Numpad3: () => choose("모름"),
    ArrowRight: () => setCur(cur + 1), Space: () => setCur(cur + 1), ArrowDown: () => setCur(cur + 1),
    ArrowLeft: () => setCur(cur - 1), ArrowUp: () => setCur(cur - 1),
    Enter: () => zoom.style.display === "flex" ? (zoom.style.display = "none") : showZoom(),
    Escape: () => zoom.style.display = "none",
  }[e.code];
  if (act) { e.preventDefault(); act(); }
});

function render1(card, i) {   // 버튼을 누른 카드만 다시 그린다 (전체를 다시 그리면 스크롤 위치가 바뀜)
  const a = answer(i);
  card.className = `card ans-${a}` + (a !== ROWS[i]["판정"] ? " changed" : "");
  card.querySelectorAll("button").forEach(b => b.classList.toggle("sel", b.dataset.v === a));
  updateCount();
}

function updateCount(shown) {
  const changed = ROWS.filter((r, i) => answer(i) !== r["판정"]).length;
  if (shown !== undefined) updateCount.shown = shown;
  document.getElementById("count").textContent = `보이는 ${updateCount.shown}장 / 전체 ${ROWS.length}장 · 판정과 다른 정답 ${changed}장`;
}

document.getElementById("filter").onchange = render;
document.getElementById("zoom").onclick = e => e.currentTarget.style.display = "none";
document.getElementById("reset").onclick = () => {
  if (confirm("고친 정답을 모두 지울까요?")) { localStorage.removeItem(KEY); location.reload(); }
};
document.getElementById("download").onclick = () => {
  const esc = v => /[",\\n]/.test(v) ? `"${v.replace(/"/g, '""')}"` : v;
  const lines = [FIELDS.join(",")].concat(ROWS.map((r, i) =>
    FIELDS.map(k => esc(String(k === "정답" ? answer(i) : (r[k] ?? "")))).join(",")));
  // BOM을 붙여 엑셀에서 열어도 한글이 안 깨지게 한다 (check_light.py의 utf-8-sig와 같음)
  const blob = new Blob(["\\ufeff" + lines.join("\\n") + "\\n"], {type: "text/csv"});
  const a = document.createElement("a"); a.href = URL.createObjectURL(blob); a.download = CSV_NAME; a.click();
};
render();
</script></body></html>
"""


if __name__ == "__main__":
    main()
