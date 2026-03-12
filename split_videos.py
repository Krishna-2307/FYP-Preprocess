import cv2
from pathlib import Path
from words_config import (
    LRW_ROOT,
    SPLIT_FRAMES_ROOT,
    SELECTED_WORDS,
    INSTANCES
)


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


def main():

    for word in SELECTED_WORDS:

        word_dir = LRW_ROOT / word

        if not word_dir.exists():
            print(f"Word not found: {word}")
            continue

        print(f"\nProcessing word: {word}")

        for split in ["train", "val", "test"]:

            split_dir = word_dir / split

            if not split_dir.exists():
                continue

            videos = sorted(split_dir.glob("*.mp4"))

            limit = INSTANCES.get(split, len(videos))

            videos = videos[:limit]

            for video in videos:

                video_name = video.stem

                output_dir = SPLIT_FRAMES_ROOT / word / split / video_name

                if output_dir.exists():
                    continue

                frames = split_video(video, output_dir)

                print(f"{word}/{split}/{video_name} → {frames} frames")


if __name__ == "__main__":
    main()