import time

import cv2
import numpy as np
from dx_engine import InferenceEngine


class DetectorDeepx:
    """
    DeepX object detector.
    """

    def __init__(
        self,
        model_path: str,
        conf_threshold: float,
        iou_threshold: float,
    ):
        self.ie = InferenceEngine(model_path)
        self.input_shape = self.ie.get_input_tensors_info()[0]["shape"][1:3]
        self.input_h, self.input_w = self.input_shape

        self.input_tensor = np.zeros(
            (1, self.input_h, self.input_w, 3), dtype=np.float32
        )

        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold

    def get_prediction(self, input_data: np.ndarray) -> tuple:
        """
        Run inference pipeline, return detections and inference time.
        """
        self._preprocess(input_data)
        output_tensor, inference_time = self._run_inference()
        boxes, classes, scores = self._postprocess(output_tensor)
        return boxes, classes, scores, inference_time

    def _preprocess(self, input_data):
        input_data = cv2.resize(
            input_data,
            (self.input_w, self.input_h),
            interpolation=cv2.INTER_NEAREST,
        )
        self.input_tensor = cv2.cvtColor(input_data, cv2.COLOR_BGR2RGB)

    def _run_inference(self):
        time_start = time.perf_counter()
        output_tensor = self.ie.run(self.input_tensor)
        inference_time = (time.perf_counter() - time_start) * 1e3

        return output_tensor, inference_time

    def _postprocess(self, predictions):
        if len(predictions) == 0 or predictions[0].ndim == 2:
            return (
                np.empty((0, 4), dtype=np.float32),
                np.empty((0,), dtype=np.uint32),
                np.empty((0,), dtype=np.float32),
            )

        predictions = predictions[0][0]
        boxes = predictions[:, :16].view(np.float32).reshape(-1, 4).transpose()
        scores = predictions[:, 20:24].view(np.float32).flatten()
        classes = predictions[:, 24:28].view(np.uint32).flatten()

        filtered_idxs = scores > self.conf_threshold
        filtered_boxes = boxes[:, filtered_idxs]
        filtered_scores = scores[filtered_idxs]
        filtered_classes = classes[filtered_idxs]

        xc, yc, w, h = filtered_boxes
        x1 = np.clip((xc - w / 2) / self.input_w, 0, 1)
        y1 = np.clip((yc - h / 2) / self.input_h, 0, 1)
        x2 = np.clip((xc + w / 2) / self.input_w, 0, 1)
        y2 = np.clip((yc + h / 2) / self.input_h, 0, 1)
        boxes_xyxy = np.stack([x1, y1, x2, y2], axis=1)
        boxes_xywh = np.stack([x1, y1, x2 - x1, y2 - y1], axis=1)

        nms_idxs = cv2.dnn.NMSBoxes(
            boxes_xywh, filtered_scores, self.conf_threshold, self.iou_threshold
        )
        nms_idxs = nms_idxs.flatten().tolist() if len(nms_idxs) > 0 else []

        return (
            boxes_xyxy[nms_idxs],
            filtered_classes[nms_idxs],
            filtered_scores[nms_idxs],
        )
