import cv2
import numpy as np
import pyudev

from object_detection.platforms import platform_config, PLATFORM

MAX_RESOLUTION = (1920, 1080)


class MediaCapture:
    """Read frames from a USB camera, CSI camera, or video file."""

    def __init__(
        self,
        media_type: str,
        source: str,
        resolution: tuple[int, int],
        framerate: int | None = None,
    ):
        self.media_type = media_type
        self.source = source
        self.resolution = resolution
        self.framerate = framerate

        if (
            self.resolution[0] > MAX_RESOLUTION[0]
            or self.resolution[1] > MAX_RESOLUTION[1]
        ):
            raise ValueError(
                f"Resolution {self.resolution[0]}x{self.resolution[1]} exceeds "
                f"maximum supported resolution {MAX_RESOLUTION[0]}x{MAX_RESOLUTION[1]}."
            )
        if media_type == "camera-csi":
            sources = platform_config.CSI_CAMERA_SOURCE
            if source not in sources:
                raise ValueError(
                    f"Unsupported CSI source {source!r} for {PLATFORM}. "
                    f"Available sources: {', '.join(sources)}."
                )
            if PLATFORM == "genio":
                self.source = platform_config.resolve_csi_source(source)
            else:
                self.source = sources[source]

        elif media_type == "camera-usb" and source == "auto":
            self.source = self.find_usb_camera_path()

        print("\nSource:", self.source, "\n")
        pipeline = self._build_pipeline()
        self.capture = cv2.VideoCapture(pipeline, cv2.CAP_GSTREAMER)

        if not self.capture.isOpened():
            self.capture.release()
            raise RuntimeError(
                f"Failed to open {media_type} source {source}.\n"
                f"GStreamer pipeline:\n{pipeline}"
            )

    def get_frame(self) -> np.ndarray:
        """
        Read and return the next frame.
        """
        if not self.capture.isOpened():
            raise RuntimeError("Frame source is closed.")

        success, frame = self.capture.read()
        if not success:
            raise RuntimeError(
                f"Failed to read a frame from "
                f"{self.media_type} source {self.source}."
            )

        return frame

    def find_usb_camera_path(self):
        context = pyudev.Context()
        for device in context.list_devices(subsystem="video4linux"):
            if device.get("ID_BUS") == "usb":
                capabilities = device.get("ID_V4L_CAPABILITIES", "")
                if ":capture:" in capabilities:
                    for link in device.device_links:
                        if link.startswith("/dev/v4l/by-id/"):
                            return link

    def _build_pipeline(self):
        width, height = self.resolution
        if self.media_type == "camera-usb":
            self._require_framerate()
            return platform_config.get_camera_usb_gstreamer_pipeline(
                self.source, width, height, self.framerate
            )

        if self.media_type == "camera-csi":
            self._require_framerate()
            return platform_config.get_camera_csi_gstreamer_pipeline(
                self.source, width, height, self.framerate
            )

        if self.media_type == "video":
            return platform_config.get_video_gstreamer_pipeline(
                self.source, width, height
            )

        raise ValueError(f"Unsupported media type: {self.media_type}")

    def _require_framerate(self):
        if self.framerate is None:
            raise ValueError(f"Framerate is required for {self.media_type}.")

    def __del__(self):
        """
        Releases video capture resources on destruction.
        """
        if hasattr(self, "capture"):
            self.release()

    def can_read_frame(self) -> bool:
        try:
            ret, _ = self.capture.read()
            return ret
        except:
            return False

    def release(self):
        try:
            if self.capture.isOpened():
                self.capture.release()
        except:
            raise RuntimeError(f"Object is not proper MediaCapture instance")
