"""
같은 시각 묶음 하나에서 강의실 재실 인원을 센다 (기능 4, 기능정의서 "재실 인원").

    인원 = (좌석 ROI 안 사람 수, CCTV 1~4) + (교탁·복도 구역 안 사람 수, 광각 CCTV 5)

흐름:
    카메라별 Detection 목록
      → split_by_conf      : 확정(≥0.5) / 애매(0.25~0.5). 애매는 세지 않고 따로 남긴다 (나중에 VLM 확인 대상)
      → anchor_point       : 확정 검출마다 기준점 하나 (bbox 중심 또는 엉덩이 중간점)      ← 직접 작성
      → count_in_seats     : 좌석 카메라의 기준점 → 어느 좌석 ROI든 안에 있는 사람 수 (인원에 씀)
      → occupied_seats     : 좌석 카메라의 기준점 → 사람이 있는 좌석 ID 집합 (기능 5·기록용, 인원에는 안 씀)
      → count_in_zones     : 구역 카메라의 기준점 → 구역별 사람 수                         ← 직접 작성
      → CountResult

왜 인원은 "좌석 수"가 아니라 "사람 수"로 세나? (2026-12-09 변경, 사용자 결정)
- 처음엔 좌석 ID 집합 크기로 셌다. 12번처럼 두 카메라에 보이는 좌석을 두 번 세지 않기 위해서였다.
- 그런데 한 좌석 ROI에 두 사람이 들어가면 1명이 된다 (11-30 16:30: 24번에 남녀 두 명 → 1명).
- 12월 145묶음 측정: 사람 수가 좌석 수보다 2묶음 더 맞았고, 12번을 두 카메라가 동시에 잡은 묶음은 0개였다.
- 그래서 인원 = 좌석 ROI 안 사람 수 (카메라별로 더함). 좌석 ID 집합은 "몇 번 자리가 찼나"용으로 따로 둔다.
- 남은 위험: 12번에 앉은 사람을 CCTV 3·4가 동시에 잡으면 2명이 된다. 데이터가 생기면 다시 잰다.
- 앉음/서 있음은 구분하지 않는다 (CLAUDE.md 제외 항목). 서 있어도 기준점이 좌석 ROI 안이면 센다.

이 파일은 판정만 한다. 사진을 읽거나 YOLO를 돌리지 않는다 (Detection만 받는다) → pytest에서 숫자로 시험할 수 있다.
"""

from dataclasses import dataclass, field

from detect.person_detector import LEFT_HIP, RIGHT_HIP, Detection
from geometry.roi import bbox_center, is_point_in_polygon
from presence.zone_loader import Zones

CONF_SURE = 0.5         # 이 이상이면 사람으로 확정 (CLAUDE.md·10월 실험과 같은 값)
KEYPOINT_MIN = 0.5      # 키포인트 신뢰도가 이보다 낮으면 "안 보임"으로 본다 (10월 실험 KPT_MIN과 같은 값)
SEAT_IMAGE_SIZE = (1920, 1080)   # seat_image_sizes를 주지 않을 때 쓰는 301호 좌석 카메라 크기 (304호는 2688x1520)
ANCHORS = ("bbox_center", "hip")

Point = tuple[float, float]


@dataclass
class CountResult:
    """묶음 하나의 인원 판정 결과."""

    total: int                                  # 재실 인원 = seated(좌석 ROI 안 사람 수) + 구역 인원 합
    occupied_seats: set[str]                    # 사람이 감지된 좌석 ID (한 좌석에 두 명이어도 하나)
    seated: int                                 # 좌석 ROI 안 사람 수 (한 좌석에 두 명이면 2)
    zone_counts: dict[str, int]                 # 구역 이름 → 사람 수 (0명 구역도 넣는다)
    ambiguous: dict[str, list[Detection]] = field(default_factory=dict)   # 카메라 → 세지 않은 애매 검출
    missing: list[str] = field(default_factory=list)                      # 사진이 빠진 카메라

    @property
    def seat_count(self) -> int:
        """사람이 있는 좌석 수. seated(사람 수)와 다르면 한 좌석에 여러 명이 잡힌 것."""
        return len(self.occupied_seats)

    @property
    def is_complete(self) -> bool:
        """빠진 카메라가 없으면 True. 빠진 카메라가 있으면 total은 '보이는 카메라 기준'이다."""
        return not self.missing


# ──────────────────────────────────────────────
# 판정의 핵심 세 함수 (2026-12-08 사용자 요청으로 Claude가 작성. 이유는 각 함수 주석)
# ──────────────────────────────────────────────

def anchor_point(det: Detection, method: str = "bbox_center") -> Point:
    """검출 하나 → 좌석·구역 판단에 쓸 기준점 (x, y).

    method
      "bbox_center": bbox 중심 (CLAUDE.md 확정 설계, 2026-11-03)
      "hip"        : 엉덩이 키포인트 중간점. 왼쪽(LEFT_HIP)·오른쪽(RIGHT_HIP) 중
                     신뢰도 ≥ KEYPOINT_MIN인 것만 쓴다.
                       - 둘 다 보이면 두 점의 가운데
                       - 하나만 보이면 그 점
                       - 둘 다 안 보이거나 det.keypoints가 None이면 bbox 중심으로 대신한다
      그 밖의 값  : ValueError

    엉덩이를 비교 후보로 두는 이유: 앉은 사람은 상체가 책상·모니터에 가려 bbox가 위쪽으로 짧아지기 쉽다.
    그러면 bbox 중심이 의자보다 앞(책상 쪽)으로 올라가 이웃 좌석 ROI에 들어갈 수 있다.
    엉덩이는 실제로 의자에 닿는 곳이라 좌석 위치를 더 정확히 가리킬 수 있다 → 정답지로 두 방식을 비교한다.
    """
    # 모르는 방식은 조용히 bbox 중심으로 넘기지 않고 멈춘다 (오타가 "비교 결과"로 둔갑하지 않게)
    if method not in ANCHORS:
        raise ValueError(f"알 수 없는 기준점 방식입니다: {method!r} (사용 가능: {', '.join(ANCHORS)})")

    center = bbox_center(det.x1, det.y1, det.x2, det.y2)
    if method == "bbox_center" or det.keypoints is None:
        return center   # pose가 아닌 모델이면 키포인트가 없다 → bbox 중심으로 대신

    # 신뢰도가 낮은 키포인트는 모델이 "여기쯤일 것"이라고 추측한 값이라 쓰지 않는다 (가려진 엉덩이)
    hips = [det.keypoints[i] for i in (LEFT_HIP, RIGHT_HIP) if det.keypoints[i][2] >= KEYPOINT_MIN]
    if not hips:
        return center
    # 둘 다 보이면 가운데, 하나만 보이면 그 점 (평균을 내면 두 경우를 한 식으로 처리할 수 있다)
    x = sum(h[0] for h in hips) / len(hips)
    y = sum(h[1] for h in hips) / len(hips)
    return x, y


def seat_of(x: float, y: float, rois: dict[str, list[list[int]]]) -> str | None:
    """점 하나 → 처음 맞은 좌석 ID (없으면 None). 경계 위 점을 한 좌석에만 넣는 규칙을 한 곳에 둔다."""
    for seat_id, polygon in rois.items():
        if is_point_in_polygon(x, y, polygon):
            return seat_id
    return None


def count_in_seats(points_by_camera: dict[str, list[Point]],
                   seat_rois: dict[str, dict[str, list[list[int]]]]) -> int:
    """좌석 카메라별 기준점 → 좌석 ROI 안 사람 수. 좌석마다 '그 좌석을 보는 카메라 중 가장 많이 센 수'를 더한다.

    occupied_seats와의 차이: 한 좌석 ROI에 점이 두 개면 occupied_seats는 좌석 1개, 이 함수는 2명.
    점 하나는 좌석 하나에만 들어가므로(seat_of) 경계 위 사람도 1명이다.

    왜 카메라별 합이 아니라 좌석별 최댓값인가 (2026-12-09 변경)
      - 304호는 CCTV 3·4가 25~35번 블록을 양 끝에서 함께 본다. 카메라별로 더하면 한 사람이 2명이 된다
        (12-08 17:56: 29·28번 두 사람이 4명으로 셈)
      - 최댓값이면: 한 사람은 1명, 한 좌석에 두 명은 2명, 한쪽에서 가려진 사람도 다른 쪽에서 보이면 센다
      - 한계: 두 카메라가 같은 좌석에서 서로 다른 사람을 하나씩만 잡으면(각 1명) 1명으로 센다
    """
    per_seat: dict[str, int] = {}   # 좌석 ID → 가장 많이 센 카메라의 수
    for camera, points in points_by_camera.items():
        rois = seat_rois.get(camera)
        if not rois:
            continue
        here: dict[str, int] = {}   # 이 카메라에서 좌석별로 센 수
        for x, y in points:
            seat = seat_of(x, y, rois)
            if seat is not None:
                here[seat] = here.get(seat, 0) + 1
        for seat, n in here.items():
            per_seat[seat] = max(per_seat.get(seat, 0), n)
    return sum(per_seat.values())


def occupied_seats(points_by_camera: dict[str, list[Point]],
                   seat_rois: dict[str, dict[str, list[list[int]]]]) -> set[str]:
    """좌석 카메라별 기준점 → 사람이 있는 좌석 ID 집합.

    points_by_camera: {"CCTV 3": [(x, y), ...], "CCTV 4": [...]}
    seat_rois       : seat.seat_roi_loader.load_seat_rois() 결과 {"CCTV 3": {"12": 다각형, ...}, ...}

    규칙
      - 기준점이 그 카메라의 어떤 좌석 다각형 안(경계 포함)에 있으면 그 좌석은 사람이 있다
      - 여러 카메라의 결과를 합집합으로 합친다 (12번처럼 두 카메라가 보는 좌석을 한 번만 세기 위함)
      - 한 좌석에 기준점이 여러 개여도 그 좌석은 한 번만 들어간다
      - seat_rois에 없는 카메라의 점은 무시한다

    경계 위의 점: is_point_in_polygon은 경계를 "안"으로 본다. 이웃 좌석은 경계선을 나눠 쓰므로
    선 위의 점은 두 좌석 모두에 들어갈 수 있다. 인원을 셀 때 한 사람이 두 좌석이 되면 1명이 2명이 되므로,
    **점 하나는 처음 맞은 좌석 하나에만 넣는다.** 어느 좌석이 되는지는 설정 파일의 좌석 순서를 따른다
    (인원 수에는 영향이 없고, 좌석별 착석(기능 5)에서는 경계 위 사람이 한쪽 좌석으로만 잡힌다).
    """
    seats: set[str] = set()   # 집합이라 같은 좌석을 여러 번 넣어도 한 번만 남는다 (12번 겹침, 한 좌석 두 사람)
    for camera, points in points_by_camera.items():
        rois = seat_rois.get(camera)
        if not rois:
            continue   # 좌석 ROI가 없는 카메라(광각 등)의 점은 좌석 판정에 쓰지 않는다
        for x, y in points:
            seat_id = seat_of(x, y, rois)   # 점 하나 = 사람 하나 = 좌석 하나 (위 docstring)
            if seat_id is not None:
                seats.add(seat_id)
    return seats


def count_in_zones(points: list[Point], zones: dict[str, list[list[int]]]) -> dict[str, int]:
    """구역 카메라의 기준점 → 구역 이름별 사람 수.

    zones: {"교탁": 다각형, "복도": 다각형}
    규칙
      - 모든 구역 이름이 결과에 있어야 한다 (사람이 없으면 0)
      - 점 하나는 구역 하나에만 센다 (교탁·복도가 맞닿은 경계 위의 사람을 두 번 세지 않게. occupied_seats와 같은 이유)
      - 어느 구역에도 없는 점은 세지 않는다 (좌석 카메라가 맡는 곳이거나 강의실 밖)
    """
    # 0으로 먼저 채워 두는 이유: 사람이 없는 구역도 결과 표에 칸이 있어야 묶음끼리 비교할 수 있다
    counts = {name: 0 for name in zones}
    for x, y in points:
        for name, polygon in zones.items():
            if is_point_in_polygon(x, y, polygon):
                counts[name] += 1
                break
    return counts


# ──────────────────────────────────────────────
# 묶음 전체 (위 세 함수를 이어 붙인다)
# ──────────────────────────────────────────────

def split_by_conf(detections: list[Detection], conf_sure: float = CONF_SURE) -> tuple[list[Detection], list[Detection]]:
    """(확정, 애매). conf_min(0.25) 미만은 PersonDetector가 이미 버렸다.
    conf_sure를 인자로 둔 이유: 평가에서 0.4/0.5/0.6을 비교하기 위함 (운영은 기본값 CONF_SURE)."""
    sure = [d for d in detections if d.conf >= conf_sure]
    ambiguous = [d for d in detections if d.conf < conf_sure]
    return sure, ambiguous


def check_image_size(camera: str, image_size: tuple[int, int], expected: tuple[int, int]) -> None:
    """ROI를 그린 사진 크기와 다르면 멈춘다.

    비율대로 맞춰 쓰는 대신 멈추는 이유: 지금 카메라는 모두 ROI를 그린 크기 그대로 찍힌다.
    크기가 다르다면 카메라 설정이 바뀌었다는 뜻이라, 조용히 맞추기보다 알아채는 편이 낫다.
    """
    if tuple(image_size) != tuple(expected):
        raise ValueError(f"{camera}: 사진 크기 {image_size}가 ROI 기준 {expected}와 다릅니다")


def count_people(detections_by_camera: dict[str, list[Detection]],
                 seat_rois: dict[str, dict[str, list[list[int]]]],
                 zones_by_camera: dict[str, Zones],
                 *,
                 image_sizes: dict[str, tuple[int, int]] | None = None,
                 missing: list[str] | None = None,
                 anchor: str = "bbox_center",
                 conf_sure: float = CONF_SURE,
                 seat_image_sizes: dict[str, tuple[int, int]] | None = None) -> CountResult:
    """묶음 하나 → CountResult.

    detections_by_camera: 사진이 있는 카메라만 넣는다. 빠진 카메라는 missing으로 따로 받는다
    image_sizes: 주면 ROI를 그린 크기와 같은지 확인한다 (스냅샷 평가에서는 넣는 것을 권장)
    anchor: anchor_point의 method ("bbox_center" / "hip") — 두 방식을 비교하기 위한 인자
    conf_sure: 확정 기준 (평가에서 조합 비교용)
    seat_image_sizes: 좌석 카메라별 ROI를 그린 사진 크기 (seat.seat_roi_loader.load_seat_image_sizes).
        안 주면 SEAT_IMAGE_SIZE(301호 1920x1080)로 확인한다
    """
    points_by_camera: dict[str, list[Point]] = {}
    zone_counts: dict[str, int] = {}
    ambiguous: dict[str, list[Detection]] = {}

    for camera, detections in detections_by_camera.items():
        sure, unsure = split_by_conf(detections, conf_sure)
        if unsure:
            ambiguous[camera] = unsure
        points = [anchor_point(d, anchor) for d in sure]

        if camera in seat_rois:
            if image_sizes and camera in image_sizes:
                expected = (seat_image_sizes or {}).get(camera, SEAT_IMAGE_SIZE)
                check_image_size(camera, image_sizes[camera], expected)
            points_by_camera[camera] = points
        elif camera in zones_by_camera:
            zones = zones_by_camera[camera]
            if image_sizes and camera in image_sizes:
                check_image_size(camera, image_sizes[camera], zones.image_size)
            # 구역 카메라가 여러 대여도 같은 이름의 구역은 더한다 (지금은 301호 광각 1대)
            for name, n in count_in_zones(points, zones.polygons).items():
                zone_counts[name] = zone_counts.get(name, 0) + n
        # 좌석도 구역도 없는 카메라의 검출은 인원에 쓰지 않는다

    # 구역 카메라가 빠졌어도 구역 이름은 0으로 남긴다 (결과 표의 칸이 묶음마다 달라지지 않게)
    for zones in zones_by_camera.values():
        for name in zones.polygons:
            zone_counts.setdefault(name, 0)

    seats = occupied_seats(points_by_camera, seat_rois)
    seated = count_in_seats(points_by_camera, seat_rois)
    return CountResult(total=seated + sum(zone_counts.values()), occupied_seats=seats, seated=seated,
                       zone_counts=zone_counts, ambiguous=ambiguous, missing=list(missing or []))
