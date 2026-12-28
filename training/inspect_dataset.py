
from pathlib import Path
import cv2
import numpy as np
import random


# Locate the project and dataset directories
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_DIR = PROJECT_ROOT / "datasets" / "nanoparticles"

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def inspect_split(split):
    image_dir = DATASET_DIR / split / "images"
    label_dir = DATASET_DIR / split / "labels"

    if not image_dir.exists() or not label_dir.exists():
        print(f"{split}: Directory missing")
        return []

    images = sorted(
        p for p in image_dir.iterdir()
        if p.suffix.lower() in IMAGE_EXTENSIONS
    )

    labels = list(label_dir.glob("*.txt"))

    missing = [
        img.name for img in images
        if not (label_dir / f"{img.stem}.txt").exists()
    ]

    print(f"\n--- {split.upper()} ---")
    print(f"Images: {len(images)}")
    print(f"Label files: {len(labels)}")
    print(f"Missing labels: {len(missing)}")

    if missing:
        print("Examples:", missing[:5])

    return images


def visualise_annotations(image_path):
    image = cv2.imread(str(image_path))

    if image is None:
        raise ValueError("Could not read image")

    height, width = image.shape[:2]

    label_path = (
        image_path.parent.parent
        / "labels"
        / f"{image_path.stem}.txt"
    )

    if not label_path.exists():
        print("Annotation file not found")
        return

    overlay = image.copy()
    particle_count = 0

    for line in label_path.read_text().splitlines():

        if not line.strip():
            continue

        values = line.split()

        class_id = int(values[0])
        coordinates = np.array(
            values[1:], dtype=np.float32
        )

        if (
            coordinates.size < 6
            or coordinates.size % 2 != 0
            or not np.isfinite(coordinates).all()
            or np.any(coordinates < 0)
            or np.any(coordinates > 1)
        ):
            print("Invalid polygon annotation")
            continue

        points = coordinates.reshape(-1, 2)

        # Convert normalised coordinates to pixels
        points[:, 0] *= width
        points[:, 1] *= height

        points = np.rint(points).astype(np.int32)

        points[:, 0] = np.clip(points[:, 0], 0, width - 1)
        points[:, 1] = np.clip(points[:, 1], 0, height - 1)

        color = tuple(
            random.randint(60, 255) for _ in range(3)
        )

        cv2.fillPoly(overlay, [points], color)

        cv2.polylines(
            image, [points], True, color, 2
        )

        particle_count += 1

    result = cv2.addWeighted(
        image, 0.65, overlay, 0.35, 0
    )

    print(f"\nSelected image: {image_path.name}")
    print(f"Annotated particles: {particle_count}")

    output_dir = PROJECT_ROOT / "outputs" / "dataset_preview"
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / "annotated_sample.jpg"
    cv2.imwrite(str(output_path), result)

    print(f"Preview saved to: {output_path}")

    cv2.imshow("Dataset Annotations", result)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":

    random.seed(42)

    train_images = inspect_split("train")
    inspect_split("valid")
    inspect_split("test")

    annotated_images = [
        img for img in train_images
        if (
            img.parent.parent
            / "labels"
            / f"{img.stem}.txt"
        ).exists()
    ]

    if annotated_images:
        sample = random.choice(annotated_images)
        visualise_annotations(sample)
    else:
        print("No annotated training images found.")
