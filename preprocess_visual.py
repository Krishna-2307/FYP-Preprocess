import cv2
import numpy as np
import mediapipe as mp
from pathlib import Path

from words_config import (
    SPLIT_FRAMES_ROOT,
    VISUAL_TENSOR_ROOT
)

from src.config.landmark_schema import LANDMARK_INDICES

TARGET_SIZE = (112, 112)
PADDING = 15

mp_face_mesh = mp.solutions.face_mesh

face_mesh = mp_face_mesh.FaceMesh(
    static_image_mode=True,
    max_num_faces=1,
    refine_landmarks=True
)

VISUAL_TENSOR_ROOT.mkdir(parents=True, exist_ok=True)


def process_video(video_dir):

    frames = []

    for frame_path in sorted(video_dir.glob("*.png")):

        frame = cv2.imread(str(frame_path))

        if frame is None:
            continue

        h, w, _ = frame.shape

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        results = face_mesh.process(rgb)

        if not results.multi_face_landmarks:
            continue

        lmks = results.multi_face_landmarks[0].landmark

        xs, ys = [], []

        for idx in LANDMARK_INDICES:
            xs.append(int(lmks[idx].x * w))
            ys.append(int(lmks[idx].y * h))

        x_min = max(0, min(xs) - PADDING)
        y_min = max(0, min(ys) - PADDING)
        x_max = min(w, max(xs) + PADDING)
        y_max = min(h, max(ys) + PADDING)

        cropped = frame[y_min:y_max, x_min:x_max]

        if cropped.size == 0:
            continue

        resized = cv2.resize(cropped, TARGET_SIZE)

        gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)

        normalized = gray.astype(np.float32) / 255.0

        frames.append(normalized)

    if len(frames) == 0:
        return None

    return np.stack(frames)


def main():

    for word_dir in SPLIT_FRAMES_ROOT.iterdir():

        for split_dir in word_dir.iterdir():

            for video_dir in split_dir.iterdir():

                arr = process_video(video_dir)

                if arr is None:
                    continue

                out_dir = VISUAL_TENSOR_ROOT / word_dir.name / split_dir.name
                out_dir.mkdir(parents=True, exist_ok=True)

                out_path = out_dir / f"{video_dir.name}.npy"

                np.save(out_path, arr)

                print(f"Saved {out_path} {arr.shape}")


if __name__ == "__main__":
    main()