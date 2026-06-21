import os
import time
import yaml
import cv2
from src.utils import load_video_stream
from src.detector import VehicleDetector


def load_config():
    with open("config/settings.yaml", "r") as f:
        return yaml.safe_load(f)


def process_live_junction_feed(video_name, detector, window_name):
    """
    Streams video frames frame-by-frame to keep VRAM footprints minimal
    and forces an interactive desktop UI pop-up window.
    """
    input_path = os.path.join("data", "input", video_name)

    if not os.path.exists(input_path):
        print(f"[WARNING] Skipping missing feed file: {video_name}")
        return True

        # Gather source feed parameters
    cap, width, height, fps = load_video_stream(input_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    print(f"\n[CAMERA ACTIVE] Opening Live Viewport for: {video_name}")
    start_time = time.time()
    processed_count = 0

    # Stream sequentially on-the-fly to keep the display responsive
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

            # Process object tracking array via the core detector logic
        annotated_frame = detector.process_frame(frame)

        # Dynamic Window Management: Update title and push pixels to display
        cv2.setWindowTitle(window_name, f"Junction Control Monitor - Leg: {video_name}")
        cv2.imshow(window_name, annotated_frame)

        # Keeps the Windows UI thread alive. Pressing 'q' exits the entire script cleanly.
        if cv2.waitKey(1) & 0xFF == ord('q'):
            print("\n[INFO] Junction monitoring halted manually by operator.")
            cap.release()
            return False

        processed_count += 1
        if processed_count % 50 == 0:
            elapsed = time.time() - start_time
            print(
                f" -> Active Feed Progress: {processed_count}/{total_frames} frames | Speed: {processed_count / elapsed:.2f} FPS")

    cap.release()
    print(f"[SUCCESS] Feed {video_name} view cycle complete.")
    return True


def run_junction_orchestrator():
    config = load_config()

    # Target 4-way leg queues
    junction_feeds = [
        "junction_north.mp4",
        "junction_south.mp4",
        "junction_east.mp4",
        "junction_west.mp4"
    ]

    print("=======================================================")
    print("🚦 STARTING TRAFFIC JUNCTION LIVE MONITORING")
    print("=======================================================")

    # Initialize a unified resizable window context once
    window_name = "Junction Control Monitor"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, 960, 540)  # Fits perfectly on your laptop screen

    # Initialize the core detector directly onto your RTX 4050
    detector = VehicleDetector(config)

    # Walk through each camera feed sequentially
    for feed in junction_feeds:
        should_continue = process_live_junction_feed(feed, detector, window_name)
        if not should_continue:
            break

            # Release unmanaged operating system window allocations
    cv2.destroyAllWindows()
    print("\n=======================================================")
    print("🚦 ALL JUNCTION STREAM CYCLES COMPLETE")
    print("=======================================================")


if __name__ == "__main__":
    run_junction_orchestrator()