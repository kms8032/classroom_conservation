# feat/frame-source

작성: 2026-12-07 · 체크리스트: FrameSource 구조로 스냅샷 수집 코드 정리 (촬영 시각·출처 기록)

> `docs/branches/`는 루트 `.gitignore`의 `docs/` 규칙 때문에 커밋되지 않아 `v2/branch_notes/`에 둔다.

## ① 무엇을 만들었나

FrameSource(#12)는 이미 있었다. 이 브랜치에서는 브랜치 프롬프트와 다른 부분을 채웠다.

- **날짜 구간별 카메라 번호 매핑** (`config/cameras.json`, `frames/camera_mapping.py`):
  301호는 IP 재부여로 폴더 번호가 바뀌었다. 폴더 이름을 날짜별로 논리 카메라 ID(10월 번호, 좌석 ROI 기준)로 바꾼다.
- **SnapshotSource 보강**: 같은 묶음으로 보는 시각 차이(tolerance) 기본값을 30초에서 120초로 바꿨다.
  시간대 필터(`time_range`, 자정을 넘는 구간 포함), 간격 필터(`every_minutes`, 정시마다 등),
  `._` 숨김 파일 조용히 무시, 이미지 지연 로딩(`load_images=False`)을 추가했다.
- **Frame 정리**: `source`는 `"snapshot"`/`"rtsp"`만 담고, 파일 경로는 `path`로 분리. 이미지는 처음 읽을 때 불러온다.
- **RTSP TCP 고정을 패키지 입구로**: `frame.py`가 cv2를 import하게 되면서 import 순서에 따라 TCP 설정이 늦게 들어갈 수 있었다.
- **스크립트**: `scripts/inspect_frames.py`(통계), `scripts/contact_sheet.py`(번호가 바뀐 날짜 확인용). `check_frames.py`는 삭제했다.

## ② 파일 구조와 데이터 흐름

```
frames/
├── __init__.py        RTSP TCP 설정 → 하위 모듈 import
├── frame.py           Frame(지연 로딩), FrameBundle
├── source.py          FrameSource (추상: read, close, _missing)
├── camera_mapping.py  CameraMapping: (강의실, 날짜) → {폴더: 카메라 ID}
├── snapshot_source.py SnapshotSource
└── rtsp_source.py     RtspSource (stream/CameraManager 감쌈)
config/cameras.json    날짜 구간별 매핑
scripts/inspect_frames.py, scripts/contact_sheet.py, scripts/roi_overlay_grid.py, scripts/data_root.py
```

호출 순서 (`SnapshotSource(...)` 생성 → `for bundle in source`):

1. `__init__` → `CameraMapping.from_file()` (mapping을 안 줬을 때) → `camera_ids(room)`로 받아야 할 카메라 목록
2. `_scan()`: `<room>/<폴더>/<날짜>/` 순회
   - `_parse_day` → `_day_in_range` (범위 밖 날짜는 매핑을 묻지도 않음)
   - `mapping.folders_on(room, day)`로 폴더 → 카메라 ID. 매핑에 없는 폴더는 모아서 경고 한 번
   - `_scan_day`: `._` 무시 → 확장자 → `parse_capture_time` → `_keep_time`(start/end, time_range)
3. 묶기: `every_minutes`가 없으면 `_group_by_first_time`, 있으면 `_group_by_slot`(`nearest_slot`)
4. `read()`: 묶음 하나 → `Frame(path=...)` 생성 → `load_images=True`면 여기서 읽어 깨진 파일은 missing으로 → `FrameBundle`

## ③ 핵심 설계 결정과 이유, 버린 대안

| 결정 | 이유 | 버린 대안과 버린 이유 |
|---|---|---|
| 매핑 날짜가 `"미정"`이면 그 강의실 읽기를 **멈춘다** | 번호를 잘못 붙이면 다른 카메라의 좌석 ROI가 씌워져, 오류 없이 정확도만 떨어진다 | 기본 규칙(camN=CCTV N)으로 계속 읽기: 바뀐 뒤 사진이 조용히 틀림 |
| 구간은 `from` 포함, `until` 미포함 | 바뀐 날짜를 두 칸에 똑같이 적으면 빈틈도 겹침도 없다 | 둘 다 포함: 경계일이 두 구간에 겹쳐 하루 차이 실수가 생김 |
| 매핑 검사는 강의실을 처음 물을 때 | 301호가 미정이어도 304호는 쓸 수 있게 | 파일을 읽을 때 전체 검사: 한 강의실 때문에 전부 막힘 |
| 정시 묶음은 "기준 시각 ±tolerance 안에서 카메라별로 가장 가까운 한 장" | 정답지가 정시 단위. 짧은 간격 캡처가 섞여도 카메라당 한 장 | 기본 묶음 뒤에 정시 근처만 남기기: 카메라마다 다른 사진이 골라져 묶음이 쪼개질 수 있음 |
| 묶음에 빈 카메라를 다른 시각 사진으로 채우지 않음 | 기능 1은 빠진 카메라가 있으면 퇴실을 확정하지 않는다. 채우면 "못 봤음"이 "없음"으로 바뀐다 | 가장 가까운 사진으로 채우기 |
| Frame을 dataclass에서 일반 클래스로 | `frame.image`를 property로 만들어야 판정 코드를 고치지 않고 지연 로딩할 수 있다 | `load_image()` 메서드 추가: 판정 코드 전체를 고쳐야 함 |
| 깨진 파일 처리는 `load_images=True`(기본)일 때만 missing | 판정용은 기존과 같고, 통계용은 수만 장을 디코딩하지 않는다 | 항상 지연 로딩: 깨진 파일이 판정 도중에 오류로 터짐 |
| `RtspSource`는 그대로 둠 | 프롬프트는 자리만 만들라고 했지만 이미 동작하는 구현이 있다 | NotImplementedError로 되돌리기: 기능 후퇴 |
| TCP 설정을 `frames/__init__.py` 맨 앞에서 | 하위 모듈을 바로 import해도 패키지 입구가 먼저 실행된다 | import 순서 주석에 기대기: `frame.py`가 cv2를 쓰면서 깨짐 |

## ④ 측정 결과와 목표 대비 판정

완료 기준(301호 매핑 확정 + 301호 통계 출력, 아래 범위 조정): **매핑 내용 확정·통계 출력은 완료, 바뀐 날짜만 미확정**.

- 범위 조정 (2026-12-07): 304호는 301호를 끝낸 뒤 진행한다 (VLM 일반화를 301호로 먼저 하기로 함).
  이 브랜치의 완료 기준은 301호 매핑 확정 + 301호 통계 출력으로 줄인다. `cameras.json`에는 304호를 아직 넣지 않는다.

- 처음에는 이 장비(3050)에서 `/home/user/data/301/cam5/2026-12-01` 하루치만 볼 수 있어 스크립트 동작만 확인했다 (`--raw`: 144묶음, 빠짐 0, 간격 143개 모두 9~11분, `--every-minutes 60`이면 24묶음).

### 301호 카메라 번호 매핑 확인 (2026-12-07)

- 방법: 10월 좌석 ROI(`classroom_301.json`, CCTV 1~4)를 폴더 cam1~4의 2026-12-04 07:00 사진(빈 강의실, 적외선)에 **모든 조합으로** 겹쳐 그린 4×4 격자(`scripts/roi_overlay_grid.py`). 좌석 칸이 의자·책상 위에 맞는 조합을 골랐다.
- 결과: **cam4→CCTV 1, cam3→CCTV 2, cam1→CCTV 3, cam2→CCTV 4**. 브랜치 프롬프트의 변경표(1→4, 2→3, 3→1, 4→2)와 같다.
  - 근거 예: CCTV 4 ROI는 cam2에서 뒷줄 9~12·앞줄 1~3이 각 의자 위에 맞고 cam1에서는 어긋난다. CCTV 1 ROI는 cam4에서 22·23·30번이 의자 위, cam3에서는 23번이 바닥이다. CCTV 2 ROI는 cam3에서 맞고 cam4에서는 17번이 바닥이다.
  - 기존 `cameras.json`은 cam1↔cam2가 **서로 바뀌어** 있었다 (cam1→CCTV 4, cam2→CCTV 3). 고쳤다. 그대로 썼다면 CCTV 3·4의 좌석 ROI가 다른 카메라 사진에 씌워져, 오류 없이 좌석 정확도만 떨어졌을 것이다.
  - 한계: 사진 1장(한 시각)을 눈으로 본 판정이다. 바뀐 뒤 5일(11-30~12-04) 13시 축소 사진(`contact_sheet`)에서 구도가 매일 같은 것은 확인했다.
- **바뀐 날짜는 미확정**: SSD의 cam1~4 사진은 2026-11-30부터만 있고 모두 바뀐 뒤 구도다. 10월 cam1~4 사진이 SSD에 없어 데이터로 날짜를 찾을 수 없다. 사용자가 확인한 뒤 채운다.

### 301호 실제 데이터 통계 (`--raw`, 외장 SSD `/mnt/d/data`, 3050, tolerance 120초)

매핑 날짜가 `"미정"`이라 폴더 이름 기준(`--raw`)으로 냈다. 이름표만 다를 뿐 묶음 수·빠짐 수는 매핑과 상관없다.

- 기간 2026-10-22 18:38 ~ 2026-12-04 23:10, 묶음 3,171개. 모든 카메라가 있는 묶음 620개(19.6%)
- 카메라별 사진(분모 = 묶음 3,171): cam1~4 각 621장(빠짐 2,550 = 80.4%), cam5 3,170장(빠짐 1)
- **빠짐 80%의 원인은 수집 기간 차이**: SSD에 cam1~4는 2026-11-30부터만 있고 cam5는 10-22부터 있다. 11-30 이전 날짜는 cam1~4가 전부 빠진다.
  11-30~12-04만 보면 cam1~4 빠짐은 11-30에 카메라당 1회, 12-01~12-04는 0회다.
- 촬영 간격: cam1~4 각 620개 중 618개 9~11분, 2개 1분 미만(짧은 간격 캡처). cam5 3,169개 중 3,162개 9~11분, 1~9분 5개, 6시간 이상 2개
- 30분 넘는 수집 중단 (cam5): 2026-10-29 16:00 → 11-16 17:17 (433.3시간), 11-27 12:10 → 11-30 16:06 (75.9시간)
- 매핑을 적용한 통계는 바뀐 날짜가 확정된 뒤 다시 낸다.

- pytest: 109개 통과 (이 중 `test_snapshot_source.py` 29개, `test_camera_mapping.py` 11개).

## ⑤ 바꿔 볼 만한 값

1. **tolerance (기본 120초)**: `inspect_frames --tolerance 30/60/120`으로 "모든 카메라가 있는 묶음" 비율이 어떻게 변하는지 본다. 120초에서도 비율이 낮다면 수집 쪽에서 카메라 간 시각이 많이 어긋난다는 뜻이다.
2. **every_minutes와 tolerance의 조합**: 정답지가 정시 단위일 때 tolerance를 experiments와 같은 5분(300초)으로 넓히면 묶음 수(분모)가 얼마나 늘고, 정시에서 먼 사진이 섞이는지 확인한다.

## ⑥ 면접에서 받을 법한 질문

1. 카메라 번호 매핑의 날짜를 모를 때, 기본 규칙으로 계속 읽지 않고 오류를 내도록 한 이유는 무엇인가요?
2. FrameBundle에서 빠진 카메라를 다른 시각의 사진으로 채우지 않는 이유를 기능 1(전원 퇴실)을 예로 설명해 주세요.
3. 이미지 지연 로딩을 넣으면서 깨진 파일 처리 방식이 어떻게 달라졌고, 왜 `load_images` 옵션으로 나눴나요?
