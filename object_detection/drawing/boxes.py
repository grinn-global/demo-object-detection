import cv2
import numpy as np

COLORS = [
    (50, 200, 150),  # Lime
    (200, 100, 100),  # Blue
    (50, 150, 250),  # Orange
    (100, 200, 100),  # Green
    (200, 200, 100),  # Cyan
    (100, 250, 250),  # Yellow
    (200, 100, 200),  # Pink
]
LINE_THICKNESS = 3
FONT_TYPE = cv2.FONT_HERSHEY_SIMPLEX
FONT_SCALE = 1
FONT_THICKNESS = 2
TEXT_COLOR = (0, 0, 0)  # Black
TEXT_PADDING = 5


class DrawingBoxes:
    """
    Draw bounding boxes and class labels on frames.
    """

    def __init__(
        self,
        labels_path: str,
    ):
        self.image_h, self.image_w = None, None

        self.labels = self._load_labels(labels_path)
        self.text_sizes = [
            cv2.getTextSize(
                label,
                FONT_TYPE,
                FONT_SCALE,
                FONT_THICKNESS,
            )
            for label in self.labels
        ]

    def draw(
        self,
        frame: np.ndarray,
        boxes: np.ndarray,
        classes: np.ndarray,
    ):
        """
        Draw bounding boxes and class labels.
        """
        if boxes.size == 0:
            return
        if self.image_h is None:
            self.image_h, self.image_w = frame.shape[:2]
        boxes = (
            boxes * np.array([self.image_w, self.image_h, self.image_w, self.image_h])
        ).astype(int)

        for (x1, y1, x2, y2), cls in zip(boxes, classes):
            color = COLORS[cls % len(COLORS)]
            cv2.rectangle(
                frame,
                (x1, y1),
                (x2, y2),
                color,
                LINE_THICKNESS,
            )
            (text_width, text_height), text_baseline = self.text_sizes[cls]
            if y1 < text_height + TEXT_PADDING + text_baseline:
                y1 = text_height + TEXT_PADDING + text_baseline
            cv2.rectangle(
                frame,
                (
                    x1 - LINE_THICKNESS // 2,
                    y1 - text_height - text_baseline - TEXT_PADDING,
                ),
                (x1 + text_width + TEXT_PADDING, y1),
                color,
                cv2.FILLED,
            )
            cv2.putText(
                frame,
                self.labels[cls],
                (x1 + TEXT_PADDING // 2, y1 - text_baseline),
                FONT_TYPE,
                FONT_SCALE,
                TEXT_COLOR,
                FONT_THICKNESS,
                cv2.LINE_AA,
            )

    @staticmethod
    def _load_labels(path):
        with open(path, "r") as f:
            return [line.strip().capitalize() for line in f if line.strip()]
