from collections import deque
from importlib.resources import files

import cv2
import numpy as np

PACKAGE_ROOT = files("object_detection")

LOGO_PATH = PACKAGE_ROOT / "assets" / "logo.png"
LOGO_POSITION = (-10, 10)

BOX_PATH = PACKAGE_ROOT / "assets" / "box.png"
BOX_POSITION = (10, -10)


class DrawingOverlay:
    """
    Draw static overlays and inference timing on frames.
    """

    def __init__(
        self,
        resolution: tuple[int, int],
        device: str,
        model: str,
    ):
        self.logo = self._load_overlay(LOGO_PATH, LOGO_POSITION, resolution)
        self.box = self._load_overlay(BOX_PATH, BOX_POSITION, resolution)
        self.inference_times = deque(maxlen=60)
        self.device = device.upper()
        self.model = model[:4].upper() + model[4:]
        self.device_text_position = (
            self.box["roi"][1].start + 10,
            self.box["roi"][0].start + 32,
        )
        self.model_text_position = (
            self.box["roi"][1].start + 10,
            self.box["roi"][0].stop - 10,
        )

    def draw(self, frame: np.ndarray, inference_time: float):
        """
        Draw overlays and averaged inference time.
        """

        self._overlay_with_mask(frame, self.logo)
        self._overlay_with_mask(frame, self.box)
        if inference_time is None:
            inference_text = f"{self.model} initializing..."
        else:
            self.inference_times.append(inference_time)
            avg_time = np.mean(self.inference_times)
            inference_text = f"{self.model} inference time: {avg_time:.1f}ms"
        cv2.putText(
            frame,
            f"AI engine: {self.device}",
            self.device_text_position,
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            frame,
            inference_text,
            self.model_text_position,
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

    @staticmethod
    def _load_overlay(path, position, resolution):
        overlay = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if overlay is None:
            raise FileNotFoundError(f"Overlay image not found at path: {path}")
        overlay_image = overlay[:, :, :3]
        overlay_mask = overlay[:, :, 3] / 255.0 >= 1

        x, y = position
        frame_w, frame_h = resolution
        overlay_h, overlay_w = overlay.shape[:2]
        x = frame_w - overlay_w + x if x < 0 else x
        y = frame_h - overlay_h + y if y < 0 else y

        fits_frame = (0 <= x <= frame_w - overlay_w) and (0 <= y <= frame_h - overlay_h)
        if not fits_frame:
            raise ValueError(
                f"Overlay {overlay_w}x{overlay_h} at position {position} "
                f"does not fit within frame {frame_w}x{frame_h}."
            )

        overlay_roi = (
            slice(y, y + overlay_h),
            slice(x, x + overlay_w),
        )

        return {
            "image": overlay_image,
            "mask": overlay_mask,
            "roi": overlay_roi,
        }

    @staticmethod
    def _overlay_with_mask(frame, overlay):
        roi = overlay["roi"]
        overlay_image = overlay["image"]
        mask = overlay["mask"].astype(np.uint8) * 255
        fg = cv2.bitwise_and(overlay_image, overlay_image, mask=mask)
        bg = cv2.bitwise_and(frame[roi], frame[roi], mask=cv2.bitwise_not(mask))
        frame[roi] = cv2.add(fg, bg)
