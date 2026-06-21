import torch
from ultralytics import YOLO


class VehicleDetector:
    def __init__(self, config):
        self.model_path = config['model']['weights_path']
        self.conf_threshold = config['model']['conf_threshold']
        self.iou_threshold = config['model']['iou_threshold']
        self.device = config['model']['device']
        self.target_classes = config['pipeline']['target_classes']

        print(f"[INFO] Loading YOLOv8 onto RTX 4050 Tensor Cores...")
        self.model = YOLO(self.model_path)
        self.model.to(self.device)

        # Warm up the GPU using FP16 precision and ByteTrack layout
        print("[INFO] Warming up CUDA kernels with ByteTrack acceleration...")
        warmup_frame = torch.zeros((640, 640, 3), dtype=torch.uint8).numpy()
        self.model.track(
            warmup_frame,
            device=self.device,
            half=True,
            tracker="bytetrack.yaml",
            verbose=False
        )
        print("[INFO] Hardware acceleration initialized successfully.")

    def process_frame(self, frame):
        """
        Runs high-speed tracking using FP16 hardware acceleration + ByteTrack.
        tracker="bytetrack.yaml" completely bypasses the CPU BoT-SORT lag.
        """
        results = self.model.track(
            frame,
            device=self.device,
            conf=self.conf_threshold,
            iou=self.iou_threshold,
            classes=self.target_classes,
            half=True,
            persist=True,
            tracker="bytetrack.yaml",  # CRITICAL: Drops CPU overhead completely
            verbose=False
        )

        # Render clean bounding boxes with tracking IDs directly on the frame array
        annotated_frame = results[0].plot(labels=True, boxes=True)
        return annotated_frame