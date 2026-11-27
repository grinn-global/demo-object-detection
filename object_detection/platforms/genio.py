"""
Genio platform specific configurations delegates and GStreamer pipelines
"""

from importlib.resources import files
from pathlib import Path

DEVICE_CHOICES = ["cpu", "gpu", "npu", "deepx"]

PACKAGE_ROOT = files("object_detection")
DELEGATES = {
    "cpu": "/usr/lib/nnapi_external_delegate.so",
    "gpu": "/usr/lib/gpu_external_delegate.so",
    "npu": str(PACKAGE_ROOT / "platforms" / "genio" / "stable_delegate_settings.json"),
}

CSI_CAMERA_SOURCE = {
    "csi0": "5-001a",
    "csi1": "3-001a",
}


def resolve_csi_source(source: str) -> str:
    connected = [
        port
        for port, device in CSI_CAMERA_SOURCE.items()
        if Path(f"/sys/bus/i2c/devices/{device}/driver").is_symlink()
    ]
    if source not in connected:
        raise RuntimeError(
            f"No sensor detected on {source}. Check the camera connection."
        )

    slot = connected.index(source)
    return f"/dev/v4l/by-path/platform-soc:mtkcam@{slot}-video-index0"


def get_camera_usb_gstreamer_pipeline(
    source: str, width: int, height: int, framerate: int
):
    return (
        f"v4l2src device={source} io-mode=mmap ! "
        f"image/jpeg,width={width},height={height},framerate={framerate}/1 ! "
        f"v4l2jpegdec ! "
        f"v4l2convert output-io-mode=dmabuf-import capture-io-mode=dmabuf ! "
        f"video/x-raw,format=BGR ! "
        f"appsink drop=true max-buffers=1 sync=false"
    )


def get_camera_csi_gstreamer_pipeline(
    source: str, width: int, height: int, framerate: int
):
    return (
        f"v4l2src device={source} ! "
        f"video/x-raw,format=NV12,"
        f"width={width},height={height},framerate={framerate}/1 ! "
        f"v4l2convert ! video/x-raw,format=BGR ! "
        f"appsink drop=true max-buffers=1 sync=false"
    )


def get_video_gstreamer_pipeline(source: str, width: int, height: int):
    return (
        f'multifilesrc location="{source}" loop=true ! '
        f"parsebin ! "
        f"v4l2h264dec ! "
        f"v4l2convert output-io-mode=dmabuf-import capture-io-mode=dmabuf ! "
        f"video/x-raw,format=BGR,width={width},height={height} ! "
        f"appsink drop=true max-buffers=1 sync=true"
    )
