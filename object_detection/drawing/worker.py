from object_detection.drawing.boxes import DrawingBoxes
from object_detection.drawing.overlay import DrawingOverlay
from object_detection.base.worker import BaseReader, BaseWorker


class DrawingWorker(BaseWorker):
    """
    Waits for camera frames, then gets latest inference results.
    Draws boxes and overlays on the frame.
    """

    def __init__(
        self,
        media_reader: BaseReader,
        detector_latest: callable,
        labels_path: str,
        resolution: tuple[int, int],
        device: str,
        model: str,
    ):
        super().__init__()
        self.boxes = DrawingBoxes(
            labels_path=labels_path,
        )
        self.overlay = DrawingOverlay(
            resolution=resolution,
            device=device,
            model=model,
        )
        self.inference_time = None
        self.media_reader = media_reader
        self.detector_latest = detector_latest
        self.start()

    def _process(self):
        frame = self.media_reader.get_result()
        detections = self.detector_latest()
        if detections is not None:
            boxes, classes, _, self.inference_time = detections
            self.boxes.draw(frame, boxes, classes)
        self.overlay.draw(frame, self.inference_time)
        return frame
