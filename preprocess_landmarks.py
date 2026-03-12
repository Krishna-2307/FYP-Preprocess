import cv2
import numpy as np
import mediapipe as mp
from pathlib import Path

from words_config import (
    SPLIT_FRAMES_ROOT,
    LANDMARK_TENSOR_ROOT
)

from src.config.landmark_schema import LANDMARK_INDICES

EXPECTED_FRAMES = 29

mp_face_mesh = mp.solutions.face_mesh

face_mesh = mp_face_mesh.FaceMesh(
    static_image_mode=True,
    max_num_faces=1,
    refine_landmarks=True
)

LANDMARK_TENSOR_ROOT.mkdir(parents=True, exist_ok=True)


def process_video(video_dir):

    sequence = []

    for frame_path in sorted(video_dir.glob("*.png")):

        image = cv2.imread(str(frame_path))

        if image is None:
            continue

        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        results = face_mesh.process(rgb)

        if not results.multi_face_landmarks:
            continue

        lmks = results.multi_face_landmarks[0].landmark

        nose = lmks[1]

        coords = np.zeros((len(LANDMARK_INDICES), 3), dtype=np.float32)

        for i, idx in enumerate(LANDMARK_INDICES):

            coords[i] = [
                lmks[idx].x - nose.x,
                lmks[idx].y - nose.y,
                lmks[idx].z - nose.z
            ]

        sequence.append(coords)

    if len(sequence) != EXPECTED_FRAMES:
        return None

    return np.stack(sequence)


def main():

    for word_dir in SPLIT_FRAMES_ROOT.iterdir():

        for split_dir in word_dir.iterdir():

            for video_dir in split_dir.iterdir():

                seq = process_video(video_dir)

                if seq is None:
                    continue

                out_dir = LANDMARK_TENSOR_ROOT / word_dir.name / split_dir.name
                out_dir.mkdir(parents=True, exist_ok=True)

                out_path = out_dir / f"{video_dir.name}.npy"

                np.save(out_path, seq)

                print(f"Saved {out_path} {seq.shape}")


if __name__ == "__main__":
    main()