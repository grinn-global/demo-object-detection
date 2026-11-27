from object_detection.platforms import platform_config
from object_detection.detector.tflite import DetectorTflite
from object_detection.base.worker import BaseReader, BaseWorker


class DetectorWorker(BaseWorker):
    """
    Waits for camera frames and runs object detection inference.
    """

    def __init__(
        self,
        detector_cfg: dict,
        media_reader: BaseReader,
        device: str,
        model: str,
    ):
        super().__init__()
        if device == "deepx":
            try:
                from dx_engine import DeviceStatus
                from object_detection.detector.deepx import DetectorDeepx
            except Exception as exc:
                raise RuntimeError(
                    "Check that DEEPX support is included in the image."
                ) from exc

            if DeviceStatus.get_device_count() == 0:
                raise RuntimeError(
                    "No DEEPX device detected. "
                    "Check that the accelerator is properly connected."
                )

            self.detector = DetectorDeepx(
                model_path=f'{detector_cfg["models"]["deepx"]}/{model}.dxnn',
                conf_threshold=detector_cfg["conf_threshold"],
                iou_threshold=detector_cfg["iou_threshold"],
            )
        else:
            self.detector = DetectorTflite(
                model_path=f'{detector_cfg["models"]["tflite"]}/{model}.tflite',
                delegate=platform_config.DELEGATES[device],
                conf_threshold=detector_cfg["conf_threshold"],
                iou_threshold=detector_cfg["iou_threshold"],
            )
        self.media_reader = media_reader
        self.start()

    def _process(self):
        frame = self.media_reader.get_result()
        return self.detector.get_prediction(frame)
