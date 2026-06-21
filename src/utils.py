import os
import cv2


def load_video_stream(video_path):
    """Initializes the video capture object and extracts video metadata."""
    if not os.path.exists(video_path):
        raise FileNotFoundError(f"Input video file not found at: {video_path}")

    cap = cv2.VideoCapture(video_path)

    # Get metadata
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)

    return cap, width, height, fps


def create_video_writer(cap, output_path, width, height, fps):
    """Creates an optimized video writer object using MP4V codec."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    return cv2.VideoWriter(output_path, fourcc, fps, (width, height))