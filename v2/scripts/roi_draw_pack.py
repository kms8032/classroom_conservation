"""
구역 ROI(교탁·복도 등)와 좌석 ROI 그리기 도구 (feat/person-count). 좌표는 사람이 직접 그린다.

두 단계로 쓴다.
  1) 만들기: 사진 1장을 넣은 HTML 한 파일을 만든다. 맥북 브라우저로 열어 클릭으로 다각형을 그리고
     "JSON 내려받기"를 누른다. (서버 없이 파일 하나로 동작 — 맥북에 파이썬 환경을 맞출 필요 없음)
  2) 적용: 내려받은 JSON을 config에 넣는다.
     구역 → config/zones_<room>.json / 좌석(--seats) → config/classroom_<room>.json의 그 카메라 seat_lines

좌석 모드(--seats): 지금 좌석 ROI를 불러와 꼭짓점을 끌어 옮기거나, 지우고 다시 찍는다.
좌석 번호 목록(seat_ids)은 바꾸지 않는다 — 좌석이 어느 카메라에 보이는지는 그대로이고 경계만 고친다.
단, 좌석이 하나도 없는 카메라(304호처럼 새 강의실)는 "+ 좌석 추가" 버튼으로 번호를 붙여 새로 그린다.
그때는 그린 좌석이 그 카메라의 seat_ids가 된다 (2026-12-09 추가).
classroom_<room>.json은 json.dumps(indent=2) 형식 그대로 다시 쓰므로 git diff에는 좌표만 바뀐다.

좌표는 원본 사진 픽셀 기준으로 저장하고, image_size를 함께 적는다.
사진 크기가 바뀌면 좌석 ROI처럼 비율대로 맞춰 쓰기 위함이다.

사진은 학생이 없는 시각(기본 이른 아침)을 고른다. HTML 안에 사진이 들어가기 때문이다.
결과 HTML은 v2/data/roi/(커밋 안 됨)에 둔다.

실행 (v2 폴더에서):
    uv run python -m scripts.roi_draw_pack --camera "CCTV 5" --at "2026-12-04 07:00" --zones 교탁 복도
    uv run python -m scripts.roi_draw_pack --seats --camera "CCTV 1" --at "2026-12-04 07:00"
    uv run python -m scripts.roi_draw_pack --apply ~/Downloads/zones_301_CCTV_5.json
    uv run python -m scripts.roi_draw_pack --apply ~/Downloads/seats_301_CCTV_1.json
    uv run python -m scripts.roi_draw_pack --room 304 --seats --camera "CCTV 1" --at "2026-10-14 08:00"   # 새 좌석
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
from seat.seat_roi_loader import build_seat_rois, load_seat_rois, to_polygon_order

V2 = Path(__file__).resolve().parent.parent

# 사람이 그릴 때 따를 기준 (HTML 위에 보인다). 판정은 "사람 bbox 중심이 ROI 안"이므로 그 기준으로 적는다
SEAT_GUIDE = ("좌석: 그 자리에 앉은 사람의 상체(bbox 중심이 오는 곳)와 의자가 들어가게, 옆 통로·뒤 좌석 바닥은 빼고 그린다. "
              "이웃 좌석과 겹치지 않게 경계를 맞댄다. 볼록한 모양만 된다(오목하게 찍어도 저장할 때 볼록하게 감싸짐).")
ZONE_GUIDE = ("구역: 좌석 카메라(CCTV 1~4)의 좌석 ROI가 이미 덮는 바닥은 빼고, 좌석 카메라가 못 보는 곳(교탁, 출입구, 가운데 통로)만 그린다. "
              "같은 사람이 좌석과 구역에 두 번 세어지지 않게 하기 위함이다.")
OUT_DIR = V2 / "data" / "roi"
DISPLAY_W = 1600       # 브라우저에 보여 줄 폭. 클릭 좌표는 원본 픽셀로 바꿔 저장한다
SEARCH_MIN = 10        # --at에서 이 시간(분) 안의 사진을 찾는다


def classroom_path(room: str) -> Path:
    return V2 / "config" / f"classroom_{room}.json"


def zones_path(room: str) -> Path:
    return V2 / "config" / f"zones_{room}.json"


def load_zones(room: str) -> dict:
    path = zones_path(room)
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {"_설명": "카메라별 구역 다각형(원본 픽셀 좌표). 그리는 도구: scripts/roi_draw_pack.py. "
                     "좌석 ROI는 classroom_<room>.json에 따로 있다"}


def camera_names(room: str) -> list[str]:
    config = json.loads(classroom_path(room).read_text(encoding="utf-8"))
    return [c["name"] for c in config["classrooms"][0]["cameras"]]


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
 이미 있는 꼭짓점은 끌어서 옮길 수 있다 (고른 구역의 점만). 되돌리기 = 마지막 점 지우기.
 다 그리면 "JSON 내려받기" → 이 PC에서 --apply 로 적용.<br>__GUIDE__</div>
<div id="zones"></div>
<button id="add" onclick="addSeat()" style="display:none">+ 좌석 추가</button>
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
// 새 좌석 모드: 좌석 번호를 직접 붙여 추가한다 (기존 좌석을 고치는 모드에서는 번호 목록을 바꾸지 않는다)
if (META.new_seats) document.getElementById("add").style.display = "inline";
function addSeat() {
  const name = (prompt("좌석 번호 (숫자, 강의실 배치도 기준)") || "").trim();
  if (!/^[0-9]+$/.test(name)) { if (name) alert("숫자만 넣어 주세요"); return; }
  if (zones[name]) { alert(name + "번은 이미 있습니다"); return; }
  zones[name] = []; current = name; draw();
}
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
  if (!current) { buttons(); return; }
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
// 고른 구역의 꼭짓점 근처(화면 10px)를 누르면 끌기, 아니면 클릭으로 새 점 추가
let dragIndex = -1, moved = false;
function toImage(e) {
  const r = cv.getBoundingClientRect();
  return [Math.round((e.clientX - r.left) * scale), Math.round((e.clientY - r.top) * scale)];
}
cv.onmousedown = e => {
  if (!current) { alert("먼저 '+ 좌석 추가'로 좌석 번호를 만드세요"); return; }
  const [x, y] = toImage(e);
  dragIndex = zones[current].findIndex(([px, py]) => Math.hypot(px - x, py - y) / scale < 10);
  moved = false;
};
cv.onmousemove = e => {
  if (dragIndex < 0) return;
  zones[current][dragIndex] = toImage(e); moved = true; draw();
};
cv.onmouseup = e => {
  if (!current) return;
  if (dragIndex < 0) { zones[current].push(toImage(e)); draw(); }
  dragIndex = -1;
};
function undo() { if (current) { zones[current].pop(); draw(); } }
function clearZone() { if (current) { zones[current] = []; draw(); } }
function result() {
  // 새 좌석 모드에서는 점을 하나도 안 찍은 좌석을 빼고 저장한다 (번호만 추가하고 안 그린 경우)
  const out = META.new_seats ? Object.fromEntries(Object.entries(zones).filter(([, p]) => p.length)) : zones;
  return { ...META, zones: out };
}
function download() {
  const bad = Object.keys(zones).filter(z => zones[z].length > 0 && zones[z].length < 3);
  if (bad.length) { alert("점이 3개 미만인 구역: " + bad.join(", ")); return; }
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([JSON.stringify(result(), null, 1)], { type: "application/json" }));
  a.download = `${META.kind}_${META.room}_${META.camera.replace(" ", "_")}.json`;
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

    new_seats = False
    if args.seats:
        # 지금 좌석 ROI(테두리 순서로 정리된 것)를 불러와 끌어서 고치게 한다
        if args.camera not in camera_names(args.room):
            raise SystemExit(f"classroom_{args.room}.json에 {args.camera}가 없습니다")
        seats = load_seat_rois(args.room).get(args.camera)
        new_seats = not seats   # 좌석이 하나도 없는 카메라 → 새로 그린다
        zones = dict(sorted((seats or {}).items(), key=lambda kv: int(kv[0])))
        kind, guide = "seats", SEAT_GUIDE
    else:
        # 이미 그린 구역이 있으면 불러와서 고칠 수 있게 한다 (처음부터 다시 그리지 않도록)
        saved = load_zones(args.room).get(args.camera, {}).get("zones", {})
        zones = {name: saved.get(name, []) for name in args.zones}
        kind, guide = "zones", ZONE_GUIDE
    meta = {"kind": kind, "room": args.room, "camera": args.camera, "photo": str(frame.path),
            "image_size": [width, height], "new_seats": new_seats}

    page = (HTML.replace("__TITLE__", f"{args.room}호 {args.camera} · {frame.captured_at:%Y-%m-%d %H:%M}")
                .replace("__META__", json.dumps(meta, ensure_ascii=False))
                .replace("__ZONES__", json.dumps(zones, ensure_ascii=False))
                .replace("__GUIDE__", guide)
                .replace("__DISPLAY_W__", str(DISPLAY_W))
                .replace("__IMAGE__", base64.b64encode(jpg.tobytes()).decode()))
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / f"{kind}_{args.room}_{args.camera.replace(' ', '_')}.html"
    out.write_text(page, encoding="utf-8")
    print(f"사진 {frame.path} ({width}x{height}) → {out}")
    print(f"맥북에서: rsync -av <이 PC>:{out} ~/Desktop/ && open ~/Desktop/{out.name}")


def apply(path: Path) -> None:
    drawn = json.loads(path.expanduser().read_text(encoding="utf-8"))
    if drawn.get("kind") == "seats":
        apply_seats(drawn)
        return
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


def apply_seats(drawn: dict) -> None:
    """그린 좌석을 classroom_<room>.json의 그 카메라 seat_lines에 넣는다. 좌석 번호 목록은 바꾸지 않는다."""
    path = classroom_path(drawn["room"])
    config = json.loads(path.read_text(encoding="utf-8"))
    camera = next((c for c in config["classrooms"][0]["cameras"] if c["name"] == drawn["camera"]), None)
    if camera is None:
        raise SystemExit(f"{path.name}에 {drawn['camera']}가 없습니다")

    seats = drawn["zones"]
    if not camera.get("seat_ids"):
        apply_new_seats(path, config, camera, drawn)
        return
    expected = {str(s) for s in camera["seat_ids"]}
    if set(seats) != expected:
        raise SystemExit(f"좌석 번호가 설정과 다릅니다: 설정 {sorted(expected, key=int)}, 그린 것 {sorted(seats, key=int)}")
    short = [s for s, pts in seats.items() if len(pts) < 3]
    if short:
        raise SystemExit(f"점이 3개 미만인 좌석: {', '.join(short)} (지운 뒤 다시 찍지 않은 좌석)")

    old = {s: [list(p) for p in pts] for s, pts in camera["seat_lines"].items()}
    # HTML은 좌석을 테두리 순서로 정리해서 불러온다. 손대지 않은 좌석은 모양이 같으므로 원래 좌표를 그대로 둔다
    # (그러지 않으면 점 순서만 바뀐 좌석까지 "바뀜"으로 잡히고 git diff가 커진다)
    def same_shape(a, b):
        return to_polygon_order(a) == to_polygon_order(b)
    camera["seat_lines"] = {s: (old[s] if same_shape(old[s], seats[s]) else seats[s])
                            for s in camera["seat_lines"]}   # 원래 좌석 순서 유지 (diff를 작게)
    build_seat_rois(config)   # 저장 전에 loader 검사를 그대로 통과하는지 확인 (실패하면 ValueError로 멈춤)

    # 원래 파일과 같은 형식(indent 2, 끝 줄바꿈 없음)으로 써서 git diff에 좌표만 보이게 한다
    path.write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
    changed = [s for s in seats if camera["seat_lines"][s] is not old[s]]
    print(f"{drawn['camera']}: 좌석 {len(seats)}개 중 {len(changed)}개 바뀜 ({', '.join(changed) or '없음'}) → {path}")


def apply_new_seats(path: Path, config: dict, camera: dict, drawn: dict) -> None:
    """좌석이 없던 카메라에 새 좌석을 넣는다. 그린 좌석 번호가 그대로 seat_ids가 된다."""
    seats = {s: pts for s, pts in drawn["zones"].items() if pts}
    if not seats:
        raise SystemExit("그린 좌석이 없습니다")
    bad = [s for s in seats if not s.isdigit()]
    short = [s for s, pts in seats.items() if len(pts) < 3]
    if bad or short:
        raise SystemExit(f"숫자가 아닌 좌석 번호: {bad or '없음'} / 점이 3개 미만: {short or '없음'}")
    if camera.get("image_size") and list(camera["image_size"]) != list(drawn["image_size"]):
        raise SystemExit(f"사진 크기 {drawn['image_size']}가 설정 {camera['image_size']}와 다릅니다")
    order = sorted(seats, key=int)
    camera["seat_ids"] = order
    camera["seat_lines"] = {s: seats[s] for s in order}
    camera["image_size"] = list(drawn["image_size"])
    build_seat_rois(config)   # loader 검사를 통과하는지 먼저 확인

    # 다른 카메라와 번호가 겹치면 "같은 좌석을 두 카메라가 본다"는 뜻이 된다 (301호 12번처럼). 의도한 것인지 보이게 알린다
    others = {s: c["name"] for c in config["classrooms"][0]["cameras"] if c is not camera for s in c.get("seat_ids", [])}
    shared = [f"{s}번({others[s]})" for s in order if s in others]
    path.write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"{drawn['camera']}: 새 좌석 {len(order)}개 ({', '.join(order)}) → {path}")
    if shared:
        print(f"  다른 카메라와 겹치는 번호: {', '.join(shared)} — 같은 좌석을 두 카메라가 보는 것이 맞는지 확인하세요")


def main() -> None:
    parser = argparse.ArgumentParser(description="구역 ROI 그리기 HTML 만들기 / 그린 결과 적용")
    parser.add_argument("--room", default="301")
    parser.add_argument("--root", help="스냅샷 최상위 폴더 (안 주면 .env의 DATA_ROOT)")
    parser.add_argument("--camera", default="CCTV 5")
    parser.add_argument("--at", default="2026-12-04 07:00", help="이 시각에 가장 가까운 사진 (학생 없는 시각 권장)")
    parser.add_argument("--zones", nargs="+", default=["교탁", "복도"], help="그릴 구역 이름")
    parser.add_argument("--seats", action="store_true", help="구역 대신 그 카메라의 좌석 ROI를 불러와 고친다")
    parser.add_argument("--apply", type=Path, help="HTML에서 내려받은 JSON을 config/zones_<room>.json에 넣는다")
    args = parser.parse_args()
    apply(args.apply) if args.apply else make_page(args)


if __name__ == "__main__":
    main()
