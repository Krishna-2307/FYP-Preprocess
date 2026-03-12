#############################################################
# LRW PREPROCESSING PIPELINE
#
# 1. Split videos into frames
# 2. Generate visual tensors
# 3. Generate landmark tensors
#############################################################

import cv2
import numpy as np
import mediapipe as mp
from pathlib import Path

from words_config import (
    LRW_ROOT,
    SPLIT_FRAMES_ROOT,
    VISUAL_TENSOR_ROOT,
    LANDMARK_TENSOR_ROOT,
    SELECTED_WORDS,
    INSTANCES
)

from src.config.landmark_schema import LANDMARK_INDICES


# ==========================================================
# MEDIAPIPE SETUP
# ==========================================================

mp_face_mesh = mp.solutions.face_mesh

face_mesh = mp_face_mesh.FaceMesh(
    static_image_mode=True,
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5
)

TARGET_SIZE = (112,112)
PADDING = 15
EXPECTED_FRAMES = 29


# ==========================================================
# STEP 1: SPLIT VIDEO INTO FRAMES
# ==========================================================

def split_video(video_path, output_dir):

    output_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(video_path))

    frame_idx = 0

    while True:

        ret, frame = cap.read()

        if not ret:
            break

        frame_path = output_dir / f"frame_{frame_idx:03d}.png"

        cv2.imwrite(str(frame_path), frame)

        frame_idx += 1

    cap.release()

    return frame_idx


# ==========================================================
# STEP 2: VISUAL STREAM PROCESSING
# ==========================================================

def process_visual(video_dir):

    frames = []

    for frame_path in sorted(video_dir.glob("*.png")):

        frame = cv2.imread(str(frame_path))

        if frame is None:
            continue

        h,w,_ = frame.shape

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        results = face_mesh.process(rgb)

        if not results.multi_face_landmarks:
            continue

        lmks = results.multi_face_landmarks[0].landmark

        xs=[]
        ys=[]

        for idx in LANDMARK_INDICES:

            xs.append(int(lmks[idx].x*w))
            ys.append(int(lmks[idx].y*h))

        x_min=max(0,min(xs)-PADDING)
        y_min=max(0,min(ys)-PADDING)
        x_max=min(w,max(xs)+PADDING)
        y_max=min(h,max(ys)+PADDING)

        cropped = frame[y_min:y_max, x_min:x_max]

        if cropped.size==0:
            continue

        resized = cv2.resize(cropped, TARGET_SIZE)

        gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)

        normalized = gray.astype(np.float32)/255.0

        frames.append(normalized)

    if len(frames)==0:
        return None

    return np.stack(frames)


# ==========================================================
# STEP 3: LANDMARK STREAM PROCESSING
# ==========================================================

def process_landmarks(video_dir):

    sequence=[]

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

        coords = np.zeros((len(LANDMARK_INDICES),3),dtype=np.float32)

        for i,idx in enumerate(LANDMARK_INDICES):

            coords[i] = [
                lmks[idx].x-nose.x,
                lmks[idx].y-nose.y,
                lmks[idx].z-nose.z
            ]

        sequence.append(coords)

    if len(sequence)!=EXPECTED_FRAMES:
        return None

    return np.stack(sequence)


# ==========================================================
# MAIN PIPELINE
# ==========================================================

def main():

    SPLIT_FRAMES_ROOT.mkdir(parents=True, exist_ok=True)
    VISUAL_TENSOR_ROOT.mkdir(parents=True, exist_ok=True)
    LANDMARK_TENSOR_ROOT.mkdir(parents=True, exist_ok=True)

    for word in SELECTED_WORDS:

        word_dir = LRW_ROOT / word

        if not word_dir.exists():
            print(f"Word not found: {word}")
            continue

        print(f"\n========== WORD: {word} ==========")

        for split in ["train","val","test"]:

            split_dir = word_dir / split

            if not split_dir.exists():
                continue

            videos = sorted(split_dir.glob("*.mp4"))

            limit = INSTANCES.get(split, len(videos))

            videos = videos[:limit]

            for video in videos:

                video_name = video.stem

                frame_dir = SPLIT_FRAMES_ROOT / word / split / video_name

                # --------------------------
                # STEP 1: SPLIT VIDEO
                # --------------------------

                if not frame_dir.exists():

                    print(f"Splitting {word}/{split}/{video_name}")

                    split_video(video, frame_dir)

                # --------------------------
                # STEP 2: VISUAL TENSOR
                # --------------------------

                visual_out = VISUAL_TENSOR_ROOT / word / split
                visual_out.mkdir(parents=True, exist_ok=True)

                visual_file = visual_out / f"{video_name}.npy"

                if not visual_file.exists():

                    visual_tensor = process_visual(frame_dir)

                    if visual_tensor is not None:

                        np.save(visual_file, visual_tensor)

                        print(f"Visual saved {visual_tensor.shape}")

                # --------------------------
                # STEP 3: LANDMARK TENSOR
                # --------------------------

                landmark_out = LANDMARK_TENSOR_ROOT / word / split
                landmark_out.mkdir(parents=True, exist_ok=True)

                landmark_file = landmark_out / f"{video_name}.npy"

                if not landmark_file.exists():

                    landmark_tensor = process_landmarks(frame_dir)

                    if landmark_tensor is not None:

                        np.save(landmark_file, landmark_tensor)

                        print(f"Landmarks saved {landmark_tensor.shape}")


    print("\nPipeline Completed.")


if __name__ == "__main__":
    main()