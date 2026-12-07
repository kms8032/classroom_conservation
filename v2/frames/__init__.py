"""이미지 입력(스냅샷·RTSP)을 판정 코드에서 떼어 내는 FrameSource. 자세한 설명은 source.py."""

import os

# RTSP를 TCP로 고정하는 설정은 cv2를 처음 import하기 "전에" 들어가야 효과가 있다.
# frame.py·snapshot_source.py도 cv2를 쓰므로 import 순서에 기대지 않고 패키지 입구에서 먼저 넣는다.
# (from frames.frame import Frame처럼 하위 모듈을 바로 불러도 이 파일이 먼저 실행된다)
os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp"

from .camera_mapping import CameraMapping, CameraMappingError  # noqa: E402
from .frame import Frame, FrameBundle  # noqa: E402
from .rtsp_source import RtspSource  # noqa: E402
from .snapshot_source import SnapshotSource  # noqa: E402
from .source import FrameSource  # noqa: E402

__all__ = [
    "CameraMapping",
    "CameraMappingError",
    "Frame",
    "FrameBundle",
    "FrameSource",
    "RtspSource",
    "SnapshotSource",
]
