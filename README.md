# Demo Object Detection

This demo runs YOLOv8 object detection on Grinn Genio 510/700 SBC and Astra 1680 SBC platforms. It supports inference on NPU, GPU, CPU, and DEEPX accelerators. The demo accepts input from a CSI camera, a USB camera, or a video file.

## Running the Demo

```text
usage: object-detection [-h] [-c CONFIG] [-d {cpu,gpu,npu,deepx}]
                        [-m {yolov8n,yolov8s,yolov8m,yolov8l,yolov8x}]
                        [-t {auto,camera-usb,camera-csi,video}] [-l]

Run object detection demo using a selected YOLOv8 model and inference backend.

options:
  -h, --help            show this help message and exit
  -c CONFIG, --config CONFIG
                        Path to config.yaml file. (default: /usr/share/grinn-demo/object-detection
                        /config.yaml)
  -d {cpu,gpu,npu,deepx}, --device {cpu,gpu,npu,deepx}
                        Inference device to use. (default: npu)
  -m {yolov8n,yolov8s,yolov8m,yolov8l,yolov8x}, --model {yolov8n,yolov8s,yolov8m,yolov8l,yolov8x}
                        Model name to use for inference. (default: yolov8n)
  -t {auto,camera-usb,camera-csi,video}, --media-type {auto,camera-usb,camera-csi,video}
                        Media input type to use. (default: auto)
  -l, --log-fps         Log output framerate. (default: False)
```
