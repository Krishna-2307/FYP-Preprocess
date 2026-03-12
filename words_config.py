from pathlib import Path

# ==========================================================
# DATASET PATH
# ==========================================================

LRW_ROOT = Path(r"E:\lrw-v1\lipread_mp4")

# ==========================================================
# OUTPUT PATHS
# ==========================================================

# Use current working directory as the project root
PROJECT_ROOT = Path.cwd()
# Base data directory
DATA_ROOT = PROJECT_ROOT / "data"

# Subdirectories
SPLIT_FRAMES_ROOT = DATA_ROOT / "processed" / "split_frames"
VISUAL_TENSOR_ROOT = DATA_ROOT / "processed" / "visual_tensors"
LANDMARK_TENSOR_ROOT = DATA_ROOT / "processed" / "landmark_tensors"

# ==========================================================
# DATASET CONTROL
# ==========================================================

INSTANCES = {
    "train": 500,
    "val": 100,
    "test": 20
}

# ==========================================================
# SELECT WORDS MANUALLY
# ==========================================================

SELECTED_WORDS = [
    "CALLED",
    "CAMERON",
    "CAMPAIGN",
    "CANCER",
    "CANNOT",
    "CAPITAL",
    "CASES",
    "CENTRAL",
    "CERTAINLY",
    "CHALLENGE",
    "CHANCE",
    "CHANGE",
    "CHANGES",
    "CHARGE",
    "CHARGES",
    "CHIEF",
    "CHILD",
    "CHILDREN",
    "CHINA",
    "CLAIMS",
    "CLEAR",
    "CLOSE",
    "CLOUD",
    "COMES",
    "COMING",
    "COMMUNITY",
    "COMPANIES",
    "COMPANY",
    "CONCERNS",
    "CONFERENCE",
    "CONFLICT",
    "CONSERVATIVE",
    "CONTINUE",
    "CONTROL",
    "COULD"
]