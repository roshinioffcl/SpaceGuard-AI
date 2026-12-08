
from pathlib import Path
import numpy as np

DATASET_DIR = Path(
    r"C:\Users\roshi\Downloads\archive\data\data"
)

TRAIN_DIR = DATASET_DIR / "train"
TEST_DIR = DATASET_DIR / "test"

shape_errors = [
    "M-6", "M-1", "M-2", "S-2", "P-10",
    "T-4", "T-5", "F-7", "M-3", "M-4",
    "M-5", "P-15", "C-1", "C-2", "T-12",
    "T-13", "F-4", "F-5", "D-14", "T-9",
    "P-14", "T-8", "P-11", "D-15", "D-16",
    "M-7", "F-8"
]

print("\n--- CHANNEL SHAPE INVESTIGATION ---")

for channel in shape_errors:

    train_data = np.load(TRAIN_DIR / f"{channel}.npy")
    test_data = np.load(TEST_DIR / f"{channel}.npy")

    print(f"\nChannel: {channel}")

    print("Train shape:", train_data.shape)
    print("Test shape:", test_data.shape)

    print("Train dimensions:", train_data.ndim)
    print("Test dimensions:", test_data.ndim)
