#!/usr/bin/env python3
"""
TensorRT YOLOv8 推理 —— 无 torch 依赖，纯 TensorRT + OpenCV + cuda-python 12.x
JetPack 6.2 / Orin Nano Super 实测 22.7 FPS（含预处理+后处理，FP16 engine）
训练营 4.7 部署流程的手写实现: 预处理 → TRT 推理 → 后处理(NMS)

前置（见 jetson-orin-inference 的 references/jetson-cv-yolo-env-setup.md）:
  - cuda-python==12.9.7（13.x 移除了 cudart；pycuda 在 Orin 编译失败）
  - engine 由 trtexec 转换: /usr/src/tensorrt/bin/trtexec --onnx=yolov8n.onnx --saveEngine=yolov8n.engine --fp16
  - 跑之前 kill llama-server 腾内存

用法:
  python3 yolo_trt.py --engine /path/yolov8n.engine --image photo.jpg   # 单张
  python3 yolo_trt.py --engine /path/yolov8n.engine                    # 摄像头 0 实时
  python3 yolo_trt.py --source video.mp4 --save out.mp4                 # 视频 → 保存
"""
import argparse
import time

import cv2
import numpy as np
import tensorrt as trt

COCO_NAMES = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
    "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat",
    "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack",
    "umbrella", "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball",
    "kite", "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket",
    "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
    "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake",
    "chair", "couch", "potted plant", "bed", "dining table", "toilet", "tv", "laptop",
    "mouse", "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier", "toothbrush",
]


class YOLO_TRT:
    def __init__(self, engine_path, conf=0.35, iou=0.45, imgsz=640):
        self.conf = conf
        self.iou = iou
        self.imgsz = imgsz
        logger = trt.Logger(trt.Logger.WARNING)
        with open(engine_path, "rb") as f, trt.Runtime(logger) as runtime:
            self.engine = runtime.deserialize_cuda_engine(f.read())
        self.context = self.engine.create_execution_context()
        # GPU 显存 buffer —— 必须 device pointer！传 CPU numpy 指针会 illegal memory access
        from cuda import cudart  # cuda-python 12.x
        self._cudart = cudart
        self.input_name = self.engine.get_tensor_name(0)
        self.output_name = self.engine.get_tensor_name(1)
        in_shape = self.engine.get_tensor_shape(self.input_name)    # (1,3,640,640)
        out_shape = self.engine.get_tensor_shape(self.output_name)  # (1,84,8400)
        self.input_size = int(np.prod(in_shape))
        self.output_size = int(np.prod(out_shape))
        err, self.d_input = cudart.cudaMalloc(self.input_size * 4)
        err, self.d_output = cudart.cudaMalloc(self.output_size * 4)
        self.h_output = np.empty(self.output_size, dtype=np.float32)
        self.in_shape = tuple(in_shape)

    def _letterbox(self, img):
        h, w = img.shape[:2]
        r = min(self.imgsz / h, self.imgsz / w)
        nh, nw = int(round(h * r)), int(round(w * r))
        resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
        canvas = np.full((self.imgsz, self.imgsz, 3), 114, dtype=np.uint8)
        dx, dy = (self.imgsz - nw) // 2, (self.imgsz - nh) // 2
        canvas[dy:dy + nh, dx:dx + nw] = resized
        return canvas, r, dx, dy

    def preprocess(self, img):
        canvas, r, dx, dy = self._letterbox(img)
        blob = canvas[:, :, ::-1].transpose(2, 0, 1).astype(np.float32) / 255.0
        blob = np.ascontiguousarray(blob)[None]
        return blob, r, dx, dy

    def infer(self, img):
        blob, r, dx, dy = self.preprocess(img)
        cudart = self._cudart
        cudart.cudaMemcpy(self.d_input, blob.ravel().ctypes.data,
                          self.input_size * 4, cudart.cudaMemcpyKind.cudaMemcpyHostToDevice)
        self.context.set_tensor_address(self.input_name, self.d_input)
        self.context.set_tensor_address(self.output_name, self.d_output)
        self.context.execute_v2([self.d_input, self.d_output])
        cudart.cudaMemcpy(self.h_output.ctypes.data, self.d_output,
                          self.output_size * 4, cudart.cudaMemcpyKind.cudaMemcpyDeviceToHost)
        out = self.h_output.reshape(1, 84, -1)
        return out, r, dx, dy

    def postprocess(self, out, r, dx, dy, img_w, img_h):
        boxes, scores, classes = [], [], []
        pred = out[0]  # 84 x 8400
        for i in range(pred.shape[1]):
            col = pred[:, i]
            cls_scores = col[4:]
            cls_id = int(np.argmax(cls_scores))
            s = float(cls_scores[cls_id])
            if s < self.conf:
                continue
            cx, cy, w, h = col[:4]
            x1 = (cx - w / 2 - dx) / r
            y1 = (cy - h / 2 - dy) / r
            x2 = (cx + w / 2 - dx) / r
            y2 = (cy + h / 2 - dy) / r
            boxes.append([x1, y1, x2, y2])
            scores.append(s)
            classes.append(cls_id)
        if not boxes:
            return []
        idx = cv2.dnn.NMSBoxes(boxes, scores, self.conf, self.iou)
        results = []
        for i in idx:
            i = int(i)
            x1, y1, x2, y2 = boxes[i]
            results.append((x1, y1, x2, y2, scores[i], classes[i]))
        return results

    def draw(self, img, dets):
        for x1, y1, x2, y2, s, c in dets:
            x1, y1, x2, y2 = map(int, (x1, y1, x2, y2))
            name = COCO_NAMES[c] if c < len(COCO_NAMES) else str(c)
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(img, f"{name} {s:.2f}", (x1, max(y1 - 8, 16)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", default="models/yolov8n.engine")
    ap.add_argument("--source", default="0")
    ap.add_argument("--image", default="")
    ap.add_argument("--save", default="")
    ap.add_argument("--conf", type=float, default=0.35)
    args = ap.parse_args()

    model = YOLO_TRT(args.engine, conf=args.conf)

    if args.image:
        img = cv2.imread(args.image)
        t0 = time.time()
        out, r, dx, dy = model.infer(img)
        dets = model.postprocess(out, r, dx, dy, img.shape[1], img.shape[0])
        dt = (time.time() - t0) * 1000
        print(f"[INFO] {dt:.1f}ms, {len(dets)} detections")
        model.draw(img, dets)
        out_path = args.save or "trt_result.jpg"
        cv2.imwrite(out_path, img)
        print("[INFO] 保存到", out_path)
        return

    cap = cv2.VideoCapture(int(args.source) if args.source.isdigit() else args.source)
    if not cap.isOpened():
        print(f"[ERROR] 打不开 {args.source}, 检查摄像头 ls /dev/video*")
        return
    writer = None
    if args.save:
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        writer = cv2.VideoWriter(args.save, cv2.VideoWriter_fourcc(*"mp4v"), 30, (w, h))
    fps_avg = 0.0
    n = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t0 = time.time()
        out, r, dx, dy = model.infer(frame)
        dets = model.postprocess(out, r, dx, dy, frame.shape[1], frame.shape[0])
        dt = (time.time() - t0) * 1000
        fps = 1000.0 / max(dt, 1e-6)
        fps_avg = fps_avg * 0.9 + fps * 0.1
        n += 1
        frame = model.draw(frame, dets)
        cv2.putText(frame, f"TensorRT {fps_avg:.1f} FPS", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        if writer:
            writer.write(frame)
        if n % 30 == 0:
            print(f"  帧 {n}: {dt:.0f}ms {fps_avg:.1f} FPS, {len(dets)} det")
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    cap.release()
    if writer:
        writer.release()
    print(f"[INFO] 完成, 平均 {fps_avg:.1f} FPS")


if __name__ == "__main__":
    main()
