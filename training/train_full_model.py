
from pathlib import Path

import torch
from ultralytics import YOLO


ROOT_DIR = Path(__file__).resolve().parent.parent

DATASET_PATH = ROOT_DIR / "datasets" / "nanoparticles" / "data.yaml"
OUTPUT_DIR = ROOT_DIR / "runs" / "segment"


def main():
    if not DATASET_PATH.is_file():
        raise FileNotFoundError(
            f"Dataset configuration not found: {DATASET_PATH}"
        )

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is not available.")

    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"Dataset: {DATASET_PATH}")

    # Initialize from pretrained segmentation weights
    model = YOLO("yolov8n-seg.pt")

    # Train the model on microscopic nanoparticles
    model.train(
        data=str(DATASET_PATH),
        epochs=100,
        imgsz=640,
        batch=4,
        device=0,
        workers=2,
        patience=20,
        optimizer="auto",
        mask_ratio=4,
        max_det=1000,
        amp=True,
        seed=42,
        deterministic=True,
        project=str(OUTPUT_DIR),
        name="nanoparticles_full_v1",
        save=True,
        plots=True,
        exist_ok=False,
    )

    print("\nTraining completed.")
    print(f"Results saved in: {model.trainer.save_dir}")


if __name__ == "__main__":
    main()
