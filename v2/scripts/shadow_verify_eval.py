"""
그림자 운영 판정(인원·조명·재실)을 사람이 매긴 정답과 비교한다.

정답지: scripts.make_count_sheet --shadow 로 만든 검증정답지.xlsx
  (그림자 운영이 5분마다 저장한 사진 = 판정에 쓴 그 화면. "촬영시각" 칸으로 DB 판정을 찾는다)
판정: data/classroom.db observations (읽기만 함)

무엇을 비교하나
- 인원   : 정답 "인원"(좌석 ROI 안)  vs observations.headcount (12-17 12:09 이후만 있음)
- 조명   : 정답 "조명"(켜짐/꺼짐)    vs observations.light (확정 상태) — 참고로 light_raw(판정 한 번)도
- 재실   : 정답 (인원 + ROI 밖) ≥ 1   vs observations.presence (확정 상태) — 참고로 people > 0 (판정 한 번의 검출)

확정 상태는 일부러 늦게 바뀐다 (재실: 3분 미검출 후 퇴실 확정, 조명: 연속 2번).
그래서 상태가 바뀐 지 RECENT_CHANGE 안의 불일치는 "전환 중"으로 따로 센다 (규칙대로의 지연이지 오판이 아님).
"알 수 없음"(재시작 직후 등)과 정답 "모름"은 분모에서 빼고 수만 보고한다.

실행 (v2 폴더에서):
    uv run python -m scripts.shadow_verify_eval --sheet data/labels/shadow_304_2026-12-15_2026-12-18/검증정답지.xlsx
    uv run python -m scripts.shadow_verify_eval --sheet <정답 화면에서 내려받은 검증정답_….csv>
결과: 정답지 폴더의 채점_불일치.csv (사진 파일 이름 포함, 사진 자체는 없음)
"""

import argparse
import csv
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

import openpyxl

from storage import DB_PATH

MATCH_WINDOW = timedelta(seconds=15)   # 사진 시각 ↔ DB 판정 시각 (판정 간격 10초, 사진이 1~2초 먼저)
RECENT_CHANGE = timedelta(minutes=4)   # 퇴실 확정 3분 + 판정 간격 여유


@dataclass
class Row:
    image: str
    at: datetime
    truth_seated: int | None
    truth_outside: int | None
    truth_light: str | None           # 켜짐 / 꺼짐 / 모름 / None(안 매김)
    missing: str
    pred_headcount: int | None = None
    pred_light: str | None = None
    pred_light_raw: str | None = None
    pred_presence: str | None = None
    pred_people: int | None = None    # 판정 한 번의 검출 수 (conf 0.5, 카메라 중복 포함)
    presence_changed: datetime | None = None   # 판정 시각 전 마지막 재실 상태 변화
    light_changed: datetime | None = None

    @property
    def truth_present(self) -> bool | None:
        if self.truth_seated is None or self.truth_outside is None:
            return None
        return self.truth_seated + self.truth_outside > 0


def _records(path: Path) -> list[dict]:
    """검증정답지.xlsx 또는 정답 화면(shadow_label_page)이 내려받은 CSV. 칸 이름이 같다."""
    if path.suffix.lower() == ".csv":
        with path.open(encoding="utf-8-sig", newline="") as f:
            return list(csv.DictReader(f))
    ws = openpyxl.load_workbook(path, data_only=True)["정답"]
    head = [c.value for c in ws[1]]
    return [dict(zip(head, values)) for values in ws.iter_rows(min_row=2, values_only=True)]


def _int(value) -> int | None:
    return None if value in (None, "") else int(value)


def read_sheet(path: Path) -> list[Row]:
    rows = []
    for r in _records(path):
        if not r.get("촬영시각"):
            continue
        rows.append(Row(image=r["사진"], at=datetime.fromisoformat(str(r["촬영시각"])),
                        truth_seated=_int(r["인원"]), truth_outside=_int(r["ROI 밖"]),
                        truth_light=(str(r["조명"]).strip() if r["조명"] else None), missing=r["빠진 카메라"] or ""))
    return rows


def attach_predictions(conn: sqlite3.Connection, room: str, rows: list[Row]) -> None:
    def ts(t):
        return t.strftime("%Y-%m-%d %H:%M:%S")
    for r in rows:
        o = conn.execute(
            "SELECT at, headcount, light, light_raw, presence, people FROM observations WHERE room = ? AND at BETWEEN ? AND ?"
            " ORDER BY ABS(strftime('%s', at) - strftime('%s', ?)) LIMIT 1",
            (room, ts(r.at - MATCH_WINDOW), ts(r.at + MATCH_WINDOW), ts(r.at))).fetchone()
        if o is None:
            continue
        r.pred_headcount, r.pred_light, r.pred_light_raw, r.pred_presence, r.pred_people = o[1:]
        for target, attr in (("presence", "presence_changed"), ("light", "light_changed")):
            c = conn.execute("SELECT at FROM state_changes WHERE room = ? AND target = ? AND at <= ? ORDER BY at DESC LIMIT 1",
                             (room, target, o[0])).fetchone()
            setattr(r, attr, datetime.fromisoformat(c[0]) if c else None)


def pct(hit: int, n: int) -> str:
    return f"{hit}/{n} = {hit / n:.1%}" if n else f"{hit}/0"


def recently_changed(changed: datetime | None, at: datetime) -> bool:
    return changed is not None and at - changed <= RECENT_CHANGE


def score_headcount(rows: list[Row]) -> tuple[list[str], list[Row]]:
    usable = [r for r in rows if r.truth_seated is not None and r.pred_headcount is not None]
    lines = [f"[인원] 정답과 인원 기록이 모두 있는 묶음 {len(usable)}개 (인원 기록은 12-17 12:09부터)"]
    wrong = [r for r in usable if r.pred_headcount != r.truth_seated]
    for name, group in (("전체", usable), ("정답 0명", [r for r in usable if r.truth_seated == 0]),
                        ("정답 1명 이상", [r for r in usable if r.truth_seated > 0])):
        exact = sum(r.pred_headcount == r.truth_seated for r in group)
        near = sum(abs(r.pred_headcount - r.truth_seated) <= 1 for r in group)
        lines.append(f"  {name}: 정확히 일치 {pct(exact, len(group))} · ±1명 {pct(near, len(group))}")
    over = sum(r.pred_headcount > r.truth_seated for r in wrong)
    lines.append(f"  틀린 {len(wrong)}개: 많이 셈 {over} · 적게 셈 {len(wrong) - over}  (목표: 일치 85%, ±1 95%)")
    return lines, wrong


def score_light(rows: list[Row]) -> tuple[list[str], list[Row]]:
    judged = [r for r in rows if r.truth_light in ("켜짐", "꺼짐") and r.pred_light is not None]
    unknown_pred = [r for r in judged if r.pred_light not in ("켜짐", "꺼짐")]
    usable = [r for r in judged if r.pred_light in ("켜짐", "꺼짐")]
    wrong = [r for r in usable if r.pred_light != r.truth_light]
    transit = [r for r in wrong if recently_changed(r.light_changed, r.at)]
    lines = [f"[조명] 정답 켜짐/꺼짐 {len(judged)}개 중 판정 '알 수 없음' {len(unknown_pred)}개 제외 → {len(usable)}개"]
    lines.append(f"  확정 상태 정확도 {pct(len(usable) - len(wrong), len(usable))}"
                 f" (틀린 {len(wrong)}개 중 상태가 바뀐 직후 {len(transit)}개)")
    for truth in ("켜짐", "꺼짐"):
        group = [r for r in usable if r.truth_light == truth]
        lines.append(f"    정답 {truth}: {pct(sum(r.pred_light == truth for r in group), len(group))}")
    raw = [r for r in judged if r.pred_light_raw in ("켜짐", "꺼짐")]
    lines.append(f"  참고 판정 한 번(light_raw): {pct(sum(r.pred_light_raw == r.truth_light for r in raw), len(raw))}")
    lines.append(f"  정답 '모름'·빈칸 {sum(r.truth_light not in ('켜짐', '꺼짐') for r in rows)}개는 뺌 (목표: 99%)")
    return lines, wrong


def score_presence(rows: list[Row]) -> tuple[list[str], list[Row]]:
    judged = [r for r in rows if r.truth_present is not None and r.pred_presence is not None]
    unknown_pred = [r for r in judged if r.pred_presence not in ("사람 있음", "비어 있음")]
    usable = [r for r in judged if r.pred_presence in ("사람 있음", "비어 있음")]

    def wrong_of(r):
        return (r.pred_presence == "사람 있음") != r.truth_present
    wrong = [r for r in usable if wrong_of(r)]
    # 사람이 나간 직후엔 3분 동안 "사람 있음"이 남는 게 규칙이다. 다만 그게 정말 직후인지는 사진 한 장으로 모르므로
    # 아래에서 '사람 있음 남음'과 '그 밖'으로 나눠 보여 주고, 판단은 사진을 보고 한다
    stay = [r for r in wrong if r.truth_present is False and r.pred_presence == "사람 있음"]
    lines = [f"[재실] 정답이 있는 묶음 {len(judged)}개 중 판정 '알 수 없음' {len(unknown_pred)}개 제외 → {len(usable)}개"]
    lines.append(f"  확정 상태 정확도 {pct(len(usable) - len(wrong), len(usable))}")
    for name, group in (("정답 사람 있음", [r for r in usable if r.truth_present]),
                        ("정답 비어 있음", [r for r in usable if not r.truth_present])):
        lines.append(f"    {name}: {pct(sum(not wrong_of(r) for r in group), len(group))}")
    lines.append(f"  틀린 {len(wrong)}개: 빈 강의실을 '사람 있음' {len(stay)} (퇴실 확정 3분 대기일 수 있음)"
                 f" · 사람 있는데 '비어 있음' {len(wrong) - len(stay)} (놓침 — 기능 1 오알림 원인)")
    raw = [r for r in judged if r.pred_people is not None]
    lines.append(f"  참고 판정 한 번(검출 > 0): {pct(sum((r.pred_people > 0) == r.truth_present for r in raw), len(raw))}")
    return lines, wrong


def main() -> None:
    parser = argparse.ArgumentParser(description="그림자 운영 판정 vs 사람 정답 (인원·조명·재실)")
    parser.add_argument("--sheet", required=True, type=Path)
    parser.add_argument("--room", default="304")
    args = parser.parse_args()

    rows = read_sheet(args.sheet)
    conn = sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True)
    attach_predictions(conn, args.room, rows)
    filled = sum(r.truth_seated is not None or r.truth_light is not None for r in rows)
    print(f"{args.room}호 정답지 묶음 {len(rows)}개 · 정답을 채운 묶음 {filled}개 · DB 판정 못 찾음 "
          f"{sum(r.pred_presence is None for r in rows)}개\n")

    report = []
    for scorer, kind in ((score_headcount, "인원"), (score_light, "조명"), (score_presence, "재실")):
        lines, wrong = scorer(rows)
        print("\n".join(lines) + "\n")
        report += [(kind, r) for r in wrong]

    out = args.sheet.parent / "채점_불일치.csv"
    with out.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["항목", "사진", "촬영시각", "정답 인원", "정답 ROI 밖", "정답 조명", "판정 인원", "판정 조명",
                    "판정 재실", "검출 수", "빠진 카메라", "재실 상태 변화", "조명 상태 변화"])
        for kind, r in report:
            w.writerow([kind, r.image, f"{r.at:%Y-%m-%d %H:%M:%S}", r.truth_seated, r.truth_outside, r.truth_light,
                        r.pred_headcount, r.pred_light, r.pred_presence, r.pred_people, r.missing,
                        f"{r.presence_changed:%m-%d %H:%M:%S}" if r.presence_changed else "",
                        f"{r.light_changed:%m-%d %H:%M:%S}" if r.light_changed else ""])
    print(f"불일치 {len(report)}개 → {out}")


if __name__ == "__main__":
    main()
