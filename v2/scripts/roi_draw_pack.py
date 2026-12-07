"""
구역 ROI(교탁·복도 등) 그리기 도구 (feat/person-count). 좌표는 사람이 직접 그린다.

두 단계로 쓴다.
  1) 만들기: 사진 1장을 넣은 HTML 한 파일을 만든다. 맥북 브라우저로 열어 클릭으로 다각형을 그리고
     "JSON 내려받기"를 누른다. (서버 없이 파일 하나로 동작 — 맥북에 파이썬 환경을 맞출 필요 없음)
  2) 적용: 내려받은 JSON을 config/zones_<room>.json에 넣는다.

좌표는 원본 사진 픽셀 기준으로 저장하고, image_size를 함께 적는다.
사진 크기가 바뀌면 좌석 ROI처럼 비율대로 맞춰 쓰기 위함이다.

사진은 학생이 없는 시각(기본 이른 아침)을 고른다. HTML 안에 사진이 들어가기 때문이다.
결과 HTML은 v2/data/roi/(커밋 안 됨)에 둔다.

실행 (v2 폴더에서):
    uv run python -m scripts.roi_draw_pack --camera "CCTV 5" --at "2026-12-04 07:00" --zones 교탁 복도
    uv run python -m scripts.roi_draw_pack --apply ~/Downloads/zones_301_CCTV_5.json
"""

import argparse
import base64
import json
import re
from datetime import datetime, timedelta
from pathlib import Path

import cv2

from frames.snapshot_source import SnapshotSource
from scripts.data_root import resolve_data_root

V2 = Path(__file__).resolve().parent.parent
OUT_DIR = V2 / "data" / "roi"
DISPLAY_W = 1600       # 브라우저에 보여 줄 폭. 클릭 좌표는 원본 픽셀로 바꿔 저장한다
SEARCH_MIN = 10        # --at에서 이 시간(분) 안의 사진을 찾는다


def zones_path(room: str) -> Path:
    return V2 / "config" / f"zones_{room}.json"


def load_zones(room: str) -> dict:
    path = zones_path(room)
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {"_설명": "카메라별 구역 다각형(원본 픽셀 좌표). 그리는 도구: scripts/roi_draw_pack.py. "
                     "좌석 ROI는 classroom_<room>.json에 따로 있다"}


def find_photo(root: Path, room: str, camera: str, at: datetime):
    """at에 가장 가까운 그 카메라 사진 1장 (매핑을 거치므로 폴더 번호를 몰라도 된다)."""
    source = SnapshotSource(root, room, [camera], start=at - timedelta(minutes=SEARCH_MIN),
                            end=at + timedelta(minutes=SEARCH_MIN))
    best = None
    for bundle in source:
        frame = bundle.frames.get(camera)
        if frame is not None and (best is None or abs(frame.captured_at - at) < abs(best.captured_at - at)):
            best = frame
    source.close()
    if best is None:
        raise SystemExit(f"{camera}의 {at} ±{SEARCH_MIN}분 사진이 없습니다")
    return best


HTML = """<!DOCTYPE html>
<html lang="ko"><head><meta charset="utf-8"><title>구역 ROI 그리기 · __TITLE__</title>
<style>
 body { font-family: -apple-system, sans-serif; margin: 12px; background: #222; color: #eee; }
 button { margin: 2px; padding: 6px 12px; font-size: 14px; }
 button.on { background: #ffd400; font-weight: bold; }
 canvas { cursor: crosshair; display: block; margin-top: 8px; }
 textarea { width: 100%; height: 120px; font-family: monospace; }
 .help { color: #aaa; font-size: 13px; }
</style></head><body>
<h3>__TITLE__</h3>
<div class="help">구역 버튼을 고르고 사진을 클릭해 꼭짓점을 찍는다 (시계 방향이든 반대든 상관없음, 3점 이상).
 되돌리기 = 마지막 점 지우기. 다 그리면 "JSON 내려받기" → 이 PC에서 --apply 로 적용.</div>
<div id="zones"></div>
<button onclick="undo()">되돌리기</button>
<button onclick="clearZone()">이 구역 지우기</button>
<button onclick="download()">JSON 내려받기</button>
<canvas id="c"></canvas>
<textarea id="out" readonly></textarea>
<script>
const META = __META__;          // camera, room, photo, image_size
const scale = META.image_size[0] / __DISPLAY_W__;
const zones = __ZONES__;        // 구역 이름 → [[x, y], ...] (원본 픽셀)
const colors = ["#ff3b30", "#34c759", "#0a84ff", "#ff9f0a", "#bf5af2"];
let current = Object.keys(zones)[0];
const img = new Image();
img.src = "data:image/jpeg;base64,__IMAGE__";
const cv = document.getElementById("c"), ctx = cv.getContext("2d");
img.onload = () => { cv.width = __DISPLAY_W__; cv.height = Math.round(img.height * __DISPLAY_W__ / img.width); draw(); };

function buttons() {
  document.getElementById("zones").innerHTML = Object.keys(zones).map(z =>
    `<button class="${z === current ? "on" : ""}" onclick="current='${z}';buttons();draw()">${z} (${zones[z].length}점)</button>`).join("");
}
function draw() {
  ctx.drawImage(img, 0, 0, cv.width, cv.height);
  Object.keys(zones).forEach((z, i) => {
    const pts = zones[z].map(([x, y]) => [x / scale, y / scale]);
    if (!pts.length) return;
    ctx.strokeStyle = ctx.fillStyle = colors[i % colors.length];
    ctx.lineWidth = z === current ? 3 : 2;
    ctx.beginPath(); pts.forEach(([x, y], k) => k ? ctx.lineTo(x, y) : ctx.moveTo(x, y));
    if (pts.length > 2) ctx.closePath();
    ctx.stroke(); ctx.globalAlpha = 0.2; if (pts.length > 2) ctx.fill(); ctx.globalAlpha = 1;
    pts.forEach(([x, y]) => { ctx.beginPath(); ctx.arc(x, y, 4, 0, 7); ctx.fill(); });
    ctx.font = "bold 18px sans-serif"; ctx.fillText(z, pts[0][0] + 6, pts[0][1] - 6);
  });
  buttons();
  document.getElementById("out").value = JSON.stringify(result(), null, 1);
}
cv.onclick = e => {
  const r = cv.getBoundingClientRect();
  zones[current].push([Math.round((e.clientX - r.left) * scale), Math.round((e.clientY - r.top) * scale)]);
  draw();
};
function undo() { zones[current].pop(); draw(); }
function clearZone() { zones[current] = []; draw(); }
function result() { return { ...META, zones }; }
function download() {
  const bad = Object.keys(zones).filter(z => zones[z].length > 0 && zones[z].length < 3);
  if (bad.length) { alert("점이 3개 미만인 구역: " + bad.join(", ")); return; }
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([JSON.stringify(result(), null, 1)], { type: "application/json" }));
  a.download = `zones_${META.room}_${META.camera.replace(" ", "_")}.json`;
  a.click();
}
</script></body></html>
"""


def make_page(args) -> None:
    root = resolve_data_root(args.root)
    frame = find_photo(root, args.room, args.camera, datetime.fromisoformat(args.at))
    image = frame.image
    height, width = image.shape[:2]
    shown = cv2.resize(image, (DISPLAY_W, int(height * DISPLAY_W / width)), interpolation=cv2.INTER_AREA)
    ok, jpg = cv2.imencode(".jpg", shown, [cv2.IMWRITE_JPEG_QUALITY, 85])
    assert ok

    # 이미 그린 구역이 있으면 불러와서 고칠 수 있게 한다 (처음부터 다시 그리지 않도록)
    saved = load_zones(args.room).get(args.camera, {}).get("zones", {})
    zones = {name: saved.get(name, []) for name in args.zones}
    meta = {"room": args.room, "camera": args.camera, "photo": str(frame.path), "image_size": [width, height]}

    page = (HTML.replace("__TITLE__", f"{args.room}호 {args.camera} · {frame.captured_at:%Y-%m-%d %H:%M}")
                .replace("__META__", json.dumps(meta, ensure_ascii=False))
                .replace("__ZONES__", json.dumps(zones, ensure_ascii=False))
                .replace("__DISPLAY_W__", str(DISPLAY_W))
                .replace("__IMAGE__", base64.b64encode(jpg.tobytes()).decode()))
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / f"zones_{args.room}_{args.camera.replace(' ', '_')}.html"
    out.write_text(page, encoding="utf-8")
    print(f"사진 {frame.path} ({width}x{height}) → {out}")
    print(f"맥북에서: rsync -av <이 PC>:{out} ~/Desktop/ && open ~/Desktop/{out.name}")


def apply(path: Path) -> None:
    drawn = json.loads(path.expanduser().read_text(encoding="utf-8"))
    zones = {name: pts for name, pts in drawn["zones"].items() if pts}   # 빈 구역은 넣지 않는다
    for name, pts in zones.items():
        if len(pts) < 3:
            raise SystemExit(f"{name}: 점이 {len(pts)}개라 다각형이 아닙니다")
    data = load_zones(drawn["room"])
    data[drawn["camera"]] = {"image_size": drawn["image_size"], "drawn_on": drawn["photo"], "zones": zones}
    out = zones_path(drawn["room"])
    text = json.dumps(data, ensure_ascii=False, indent=2)
    text = re.sub(r"\[\s+(-?\d+),\s+(-?\d+)\s+\]", r"[\1, \2]", text)   # 점 [x, y]를 한 줄로 (사람이 열어 고치기 쉽게)
    out.write_text(text + "\n", encoding="utf-8")
    print(f"{drawn['camera']}: {', '.join(f'{k} {len(v)}점' for k, v in zones.items())} → {out}")


def main() -> None:
    parser = argparse.ArgumentParser(description="구역 ROI 그리기 HTML 만들기 / 그린 결과 적용")
    parser.add_argument("--room", default="301")
    parser.add_argument("--root", help="스냅샷 최상위 폴더 (안 주면 .env의 DATA_ROOT)")
    parser.add_argument("--camera", default="CCTV 5")
    parser.add_argument("--at", default="2026-12-04 07:00", help="이 시각에 가장 가까운 사진 (학생 없는 시각 권장)")
    parser.add_argument("--zones", nargs="+", default=["교탁", "복도"], help="그릴 구역 이름")
    parser.add_argument("--apply", type=Path, help="HTML에서 내려받은 JSON을 config/zones_<room>.json에 넣는다")
    args = parser.parse_args()
    apply(args.apply) if args.apply else make_page(args)


if __name__ == "__main__":
    main()
