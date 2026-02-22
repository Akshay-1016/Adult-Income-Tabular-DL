from dataclasses import dataclass
from pathlib import Path


@dataclass
class Config:
    PROJECT_ROOT = Path(__file__).resolve().parents[1]
    DATA_DIR = PROJECT_ROOT / "data"

    TRAIN_FILE = DATA_DIR / "adult.data"
    TEST_FILE = DATA_DIR / "adult.test"

    RANDOM_SEED = 42
    BATCH_SIZE = 256
    LEARNING_RATE = 0.001
    EPOCHS = 15
    VALIDATION_SPLIT = 0.2