"""이미지 입력(스냅샷·RTSP)을 판정 코드에서 떼어 내는 FrameSource. 자세한 설명은 source.py."""

from .frame import Frame, FrameBundle

# rtsp_source를 snapshot_source보다 먼저 import한다.
# rtsp_source가 불러오는 stream/rtsp_reader.py가 "import cv2 전에" RTSP를 TCP로 고정하는 설정을 넣기 때문이다.
from .rtsp_source import RtspSource
from .snapshot_source import SnapshotSource
from .source import FrameSource

__all__ = ["Frame", "FrameBundle", "FrameSource", "RtspSource", "SnapshotSource"]
