"""
Astra platform specific configurations delegates and GStreamer pipelines
"""

import os

os.environ["WAYLAND_DISPLAY"] = "wayland-1"

DEVICE_CHOICES = ["cpu", "npu", "deepx"]

DELEGATES = {
    "cpu": None,
    "npu": "/usr/lib/libvx_delegate.so",
}

CSI_CAMERA_SOURCE = {"csi0": "/dev/v4l/by-path/platform-soc:isp_vsi_video-video-index0"}


def get_camera_usb_gstreamer_pipeline(
    source: str, width: int, height: int, framerate: int
):
    return (
        f"v4l2src device={source} ! "
        f"image/jpeg,width={width},height={height},framerate={framerate}/1 ! "
        f"jpegdec ! "
        f"videoconvert ! video/x-raw,format=BGR ! "
        f"appsink drop=true max-buffers=1 sync=false"
    )


def get_camera_csi_gstreamer_pipeline(
    source: str, width: int, height: int, framerate: int
):
    return (
        f"v4l2src device={source} ! "
        f"video/x-raw,format=NV12,"
        f"width={width},height={height},framerate={framerate}/1 ! "
        f"videoconvert ! video/x-raw,format=BGR ! "
        f"appsink drop=true max-buffers=1 sync=false"
    )


def get_video_gstreamer_pipeline(source: str, width: int, height: int):
    return (
        f'multifilesrc location="{source}" loop=true ! '
        f"parsebin ! "
        f"v4l2h264dec ! "
        f"v4l2convert ! "
        f"video/x-raw,format=NV12,width={width},height={height} ! "
        f"videoconvert ! video/x-raw,format=BGR ! "
        f"appsink drop=true max-buffers=1 sync=true"
    )
