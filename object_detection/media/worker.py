from object_detection.media.capture import MediaCapture
from object_detection.base.worker import BaseWorker


class MediaWorker(BaseWorker):
    """
    Worker continuously reads frames from input media capture.
    """

    def __init__(
        self,
        media_cfg: dict,
        media_type: str,
    ):
        super().__init__()
        config_map = {
            "camera-usb": media_cfg["camera"]["usb"],
            "camera-csi": media_cfg["camera"]["csi"],
            "video": media_cfg["video"],
        }

        if media_type == "auto":
            self.media_capture = self._auto_chose_media(config_map)
        else:
            config = config_map[media_type]
            self.media_capture = MediaCapture(
                media_type=media_type,
                source=config["source"],
                resolution=tuple(config["resolution"]),
                framerate=config.get("framerate"),
            )
        self.start()

    def get_resolution(self) -> tuple[int, int]:
        return self.media_capture.resolution

    def _create_media_capture(self, config: dict, media: str) -> MediaCapture:
        return MediaCapture(
            media_type=media,
            source=config["source"],
            resolution=tuple(config["resolution"]),
            framerate=config.get("framerate"),
        )

    def _auto_chose_media(self, config_map: dict):
        for media in ("camera-csi", "camera-usb"):
            try:
                camera = self._create_media_capture(config_map[media], media)

                if camera.can_read_frame():
                    print(f"Using input source: {media}")
                    return camera

                camera.release()

            except RuntimeError as exc:
                print(f"Input source unavailable: {media}: {exc}")

        print(f"Using video input source: {config_map["video"]["source"]}")
        return self._create_media_capture(config_map["video"], "video")

    def _process(self):
        return self.media_capture.get_frame()
