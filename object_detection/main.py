"""
Application entry point.
Main loop coordinating all workers and display.
"""

import argparse
import time

import cv2

from object_detection.platforms import platform_config
from object_detection.config import load_config
from object_detection.detector.worker import DetectorWorker
from object_detection.drawing.worker import DrawingWorker
from object_detection.media.worker import MediaWorker

WINDOW_NAME = "Object Detection Demo"


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run object detection demo using a selected YOLOv8 model and inference backend.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "-c",
        "--config",
        default="/usr/share/grinn-demo/object-detection/config.yaml",
        help="Path to config.yaml file.",
    )
    parser.add_argument(
        "-d",
        "--device",
        choices=platform_config.DEVICE_CHOICES,
        default="npu",
        help="Inference device to use.",
    )
    parser.add_argument(
        "-m",
        "--model",
        choices=["yolov8n", "yolov8s", "yolov8m", "yolov8l", "yolov8x"],
        default="yolov8n",
        help="Model name to use for inference.",
    )
    parser.add_argument(
        "-t",
        "--media-type",
        choices=["auto", "camera-usb", "camera-csi", "video"],
        default="auto",
        help="Media input type to use.",
    )
    parser.add_argument(
        "-l",
        "--log-fps",
        action="store_true",
        help="Log output framerate.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    cfg = load_config(args.config)

    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.setWindowProperty(WINDOW_NAME, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

    media_worker = MediaWorker(
        media_cfg=cfg["media"],
        media_type=args.media_type,
    )
    detector_worker = DetectorWorker(
        detector_cfg=cfg["detector"],
        media_reader=media_worker.get_reader(copy_result=False),
        device=args.device,
        model=args.model,
    )
    drawing_worker = DrawingWorker(
        media_reader=media_worker.get_reader(),
        detector_latest=detector_worker.get_latest,
        labels_path=cfg["detector"]["labels"],
        resolution=media_worker.get_resolution(),
        device=args.device,
        model=args.model,
    )
    drawing_reader = drawing_worker.get_reader(copy_result=False)

    if args.log_fps:
        fps_frame_count = 0
        fps_start = time.perf_counter()

    try:
        while True:
            frame = drawing_reader.get_result()
            cv2.imshow(WINDOW_NAME, frame)
            key = cv2.waitKey(1)
            if key == ord("q"):
                break

            if args.log_fps:
                fps_frame_count += 1
                now = time.perf_counter()
                elapsed = now - fps_start
                if elapsed >= 1.0:
                    fps = fps_frame_count / elapsed
                    print(f"FPS: {fps:.2f}", end="\r")
                    fps_frame_count = 0
                    fps_start = now

            media_worker.check_error()
            detector_worker.check_error()
            drawing_worker.check_error()

    except KeyboardInterrupt:
        print("Shutting down...")

    finally:
        media_worker.terminate()
        detector_worker.terminate()
        drawing_worker.terminate()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
