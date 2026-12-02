import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT_DIR))

from src.pipelines.training import train_model

if __name__ == "__main__":
    print(">>> RECOVERY MODE: Loading existing checkpoints and saving model...")
    # Rebuild the saved model artifact and candidate index from the best checkpoint.
    train_model(only_save=True)
    print(">>> Model recovery complete. You can now proceed to evaluation.")
