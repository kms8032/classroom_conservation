# 스마트 강의실 모니터링 V2

프로젝트 정의는 `CLAUDE.md`, 기능별 규칙은 `기능정의서.md`, 브랜치별 설명은 `branch_notes/`를 본다.
모든 명령은 `v2/` 폴더에서 실행한다.

## 테스트

```bash
uv run python -m pytest
```

## 실행 방법: FrameSource (스냅샷)

### 준비
1. 저장소 루트 `.env`에 `DATA_ROOT`를 적는다 (`.env.example` 참고). 매번 `--root`로 줘도 된다.
2. `config/cameras.json`에 강의실별로 "폴더 이름 → 카메라 ID" 매핑을 날짜 구간별로 적는다.
   - 날짜가 `"미정"`이면 그 강의실은 읽히지 않는다 (번호를 잘못 붙인 채 판정하지 않기 위함).
   - 301호: 바뀐 뒤 매핑은 아래 `roi_overlay_grid`로 확인했다(2026-12-07). 경계 2026-11-30은 cam1~4 데이터 시작일이고 실제 변경일이 아니다. 10월 cam1~4 사진을 추가하기 전에 실제 날짜로 바꾼다.

### 스냅샷 통계 (분모 확인)
```bash
uv run python -m scripts.inspect_frames --room 301 --start 2026-11-20 --end 2026-11-30
uv run python -m scripts.inspect_frames --room 301 --raw              # 매핑 없이 폴더 이름 그대로
uv run python -m scripts.inspect_frames --room 301 --every-minutes 60 # 정시 묶음 기준
```
출력: 묶음 수와 완전한 묶음 비율, 카메라별 빠진 횟수, 촬영 간격 분포, 30분 넘는 간격, 날짜별 요약.

### 카메라 번호 확인용 축소 사진
```bash
uv run python -m scripts.contact_sheet --room 301 --at 12:00
```
행 = 날짜, 열 = 카메라 폴더. `v2/data/contact_sheets/`에 저장된다 (학생이 찍힐 수 있어 커밋 안 됨).

### 좌석 ROI × 폴더 격자 (어느 폴더가 어느 카메라인지)
```bash
uv run python -m scripts.roi_overlay_grid --room 301 --day 2026-12-04 --at 07:00
```
행 = 좌석 ROI의 카메라(CCTV 1~4), 열 = 폴더(cam1~4). ROI가 의자·책상에 맞는 칸이 올바른 짝이다. `v2/data/roi_overlay/`에 저장된다.

### 코드에서 쓰기
```python
from datetime import datetime, time
from frames import SnapshotSource

source = SnapshotSource(
    "/mnt/d/data", "301",
    start=datetime(2026, 11, 20), end=datetime(2026, 11, 21, 23, 59, 59),
    time_range=(time(22), time(6)),  # 야간만 (자정을 넘는 구간)
    every_minutes=60,                # 정시마다 한 묶음
)
for bundle in source:
    bundle.captured_at, bundle.frames, bundle.missing
```
