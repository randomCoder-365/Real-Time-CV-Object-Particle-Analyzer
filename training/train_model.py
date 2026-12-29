
from pathlib import Path

import torch
from ultralytics import YOLO


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_CONFIG = PROJECT_ROOT / "datasets" / "nanoparticles" / "data.yaml"
OUTPUT_DIR = PROJECT_ROOT / "runs" / "segment"


def train_model():
    if not DATASET_CONFIG.is_file():
        raise FileNotFoundError(
            f"Dataset configuration not found: {DATASET_CONFIG}"
        )

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is unavailable. Check your PyTorch GPU installation."
        )

    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"Dataset: {DATASET_CONFIG}")

    model = YOLO("yolov8n-seg.pt")

    model.train(
        data=str(DATASET_CONFIG),
        epochs=5,
        imgsz=640,
        batch=4,
        device=0,
        workers=0,
        project=str(OUTPUT_DIR),
        name="nanoparticles_trial",
        pretrained=True,
        seed=42,
        plots=True,
        save=True,
    )

    print("\nTraining completed.")
    print(f"Results saved to: {model.trainer.save_dir}")


if __name__ == "__main__":
    train_model()
