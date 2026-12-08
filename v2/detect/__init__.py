"""사람 검출 (YOLO-pose 감싸기). 판정 코드는 Detection만 안다."""

from detect.person_detector import Detection, PersonDetector

__all__ = ["Detection", "PersonDetector"]
