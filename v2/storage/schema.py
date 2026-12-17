"""
SQLite 표 구조를 한곳에 모은다 (CLAUDE.md 데이터 저장 규칙: "표 구조는 v2/ 안 한 파일에").

무엇을 저장하나 (쌓이는 기록만. 실시간 상태는 메모리, 고정 설정은 JSON)
- runs          : 실행 한 번 (언제, 어느 강의실, 어떤 설정, 어느 코드 버전) → 결과를 재현하려고
- observations  : 판정 한 번 (사람 수, 빠진 카메라, 조명) → 나중에 슬랙 기록을 붙여 다시 재생할 수 있게
- state_changes : 재실·조명 확정 상태가 바뀐 순간 → 기간·시간대별 통계
- alerts        : 알림 (보냈는지 여부 포함, 그림자 운영은 보내지 않음) → 잘못된 알림 분석

기록은 지우지 않는다. 시각은 ISO 문자열 "YYYY-MM-DD HH:MM:SS" (SQLite 날짜 함수가 그대로 읽는다).
"""

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    id          INTEGER PRIMARY KEY,
    room        TEXT NOT NULL,
    started_at  TEXT NOT NULL,
    mode        TEXT NOT NULL,          -- shadow(기록만) / live(슬랙 전송)
    settings    TEXT NOT NULL,          -- JSON: 판정 간격, conf, WatchSettings 등
    git_commit  TEXT                    -- 실행한 코드 버전 (CLAUDE.md: 실험 결과에 커밋 해시)
);

CREATE TABLE IF NOT EXISTS observations (
    id          INTEGER PRIMARY KEY,
    run_id      INTEGER NOT NULL REFERENCES runs(id),
    room        TEXT NOT NULL,
    at          TEXT NOT NULL,
    people      INTEGER NOT NULL,
    missing     TEXT NOT NULL,          -- JSON 목록 (빠진 카메라)
    light_raw   TEXT NOT NULL,          -- 이 판정 한 번의 조명 (연속 판정 전)
    light       TEXT NOT NULL,          -- 확정 조명 상태
    presence    TEXT NOT NULL,          -- 확정 재실 상태
    watching    INTEGER NOT NULL,       -- 감시 시간이었나 (0/1)
    elapsed_ms  INTEGER,                -- 이 판정에 걸린 시간 (5060 "1분 주기" 조건 확인용)
    headcount   INTEGER,                -- 재실 인원(기능 4): 좌석 ROI 안 + 교탁·복도. 계산 못 했으면 NULL
    headcount_detail TEXT               -- JSON: 좌석 인원, 구역별 인원, 찬 좌석 (인원 오판 확인용)
);
CREATE INDEX IF NOT EXISTS idx_observations_room_at ON observations(room, at);

CREATE TABLE IF NOT EXISTS state_changes (
    id          INTEGER PRIMARY KEY,
    run_id      INTEGER NOT NULL REFERENCES runs(id),
    room        TEXT NOT NULL,
    at          TEXT NOT NULL,
    target      TEXT NOT NULL,          -- presence / light
    before      TEXT NOT NULL,
    after       TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS alerts (
    id          INTEGER PRIMARY KEY,
    run_id      INTEGER NOT NULL REFERENCES runs(id),
    room        TEXT NOT NULL,
    at          TEXT NOT NULL,
    kind        TEXT NOT NULL,
    message     TEXT NOT NULL,
    details     TEXT NOT NULL,          -- JSON (마지막 검출, 보고 인정 범위 등)
    sent        INTEGER NOT NULL,       -- 실제로 슬랙에 보냈나 (그림자 운영은 0)
    image_dir   TEXT                    -- 알림 순간 사진을 저장한 폴더 (확인용, 사진 자체는 DB에 넣지 않음)
);
"""

# 이미 만들어진 DB에 나중에 추가한 칸. CREATE TABLE IF NOT EXISTS는 있는 표를 고치지 않으므로
# 없는 칸만 ALTER TABLE로 더한다 (기존 기록은 NULL로 남는다, 지우지 않음)
ADDED_COLUMNS = {
    "observations": [("headcount", "INTEGER"), ("headcount_detail", "TEXT")],   # 2026-12-17 기능 4 연결
}
