import time

import cv2
import numpy as np
from object_detection.platforms import PLATFORM

if PLATFORM == "astra":
    import ai_edge_litert.interpreter as tflite
else:
    import tflite_runtime.interpreter as tflite


class DetectorTflite:
    """
    TensorFlow Lite object detector.
    """

    def __init__(
        self,
        model_path: str,
        delegate: str,
        conf_threshold: float,
        iou_threshold: float,
    ):
        if delegate is None:
            kwargs = {}
        elif delegate.endswith(".so"):
            kwargs = {
                "experimental_delegates": [tflite.load_delegate(delegate)],
            }
        else:
            kwargs = {
                "experimental_stable_delegates": [delegate],
            }
        self.interpreter = tflite.Interpreter(
            model_path=model_path,
            **kwargs,
        )
        self.interpreter.allocate_tensors()

        input_details = self.interpreter.get_input_details()
        output_details = self.interpreter.get_output_details()
        self.input_index = input_details[0]["index"]
        self.output_index = output_details[0]["index"]
        self.input_shape = input_details[0]["shape"][1:3]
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
        input_data = cv2.cvtColor(input_data, cv2.COLOR_BGR2RGB)
        self.input_tensor[0] = input_data.astype(np.float32) * (1.0 / 255.0)

    def _run_inference(self):
        time_start = time.perf_counter()
        self.interpreter.set_tensor(self.input_index, self.input_tensor)
        self.interpreter.invoke()
        output_tensor = self.interpreter.get_tensor(self.output_index)
        inference_time = (time.perf_counter() - time_start) * 1e3

        return output_tensor, inference_time

    def _postprocess(self, predictions):
        predictions = np.squeeze(predictions)
        scores = np.max(predictions[4:], axis=0)
        filtered_idxs = scores > self.conf_threshold
        filtered_predictions = predictions[:, filtered_idxs]
        filtered_scores = scores[filtered_idxs]

        xc, yc, w, h = filtered_predictions[0:4]
        x1 = np.clip(xc - w / 2, 0, 1)
        y1 = np.clip(yc - h / 2, 0, 1)
        x2 = np.clip(xc + w / 2, 0, 1)
        y2 = np.clip(yc + h / 2, 0, 1)
        boxes_xyxy = np.stack([x1, y1, x2, y2], axis=1)
        boxes_xywh = np.stack([x1, y1, x2 - x1, y2 - y1], axis=1)
        classes = np.argmax(filtered_predictions[4:], axis=0)

        nms_idxs = cv2.dnn.NMSBoxes(
            boxes_xywh, filtered_scores, self.conf_threshold, self.iou_threshold
        )
        nms_idxs = nms_idxs.flatten().tolist() if len(nms_idxs) > 0 else []

        return boxes_xyxy[nms_idxs], classes[nms_idxs], filtered_scores[nms_idxs]
