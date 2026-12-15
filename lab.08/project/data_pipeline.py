from pathlib import Path
from io import BytesIO
from collections import Counter
import json

import pyarrow.parquet as pq
from PIL import Image, ImageOps

DATA_DIR = Path("data/stanford_cars/data")
OUTPUT_DIR = Path("data/stanford_cars/processed")
IMAGE_SIZE = (224, 224)
NUM_CLASSES = 196


def process_split(split):
    files = sorted(DATA_DIR.glob(f"{split}-*.parquet"))

    if not files:
        raise FileNotFoundError(f"No files found for {split}")

    counts = Counter()
    total = 0
    invalid = 0

    for file in files:
        print(f"Processing: {file.name}")

        parquet = pq.ParquetFile(file)

        for batch in parquet.iter_batches(batch_size=64):
            for row in batch.to_pylist():
                try:
                    label = int(row["label"])

                    if not 0 <= label < NUM_CLASSES:
                        raise ValueError("Invalid label")

                    with Image.open(
                        BytesIO(row["image"]["bytes"])
                    ) as image:
                        image = ImageOps.exif_transpose(image)
                        image = image.convert("RGB")
                        image = image.resize(
                            IMAGE_SIZE,
                            Image.Resampling.BILINEAR
                        )

                        class_dir = (
                            OUTPUT_DIR / split / f"{label:03d}"
                        )
                        class_dir.mkdir(
                            parents=True, exist_ok=True
                        )

                        image.save(
                            class_dir / f"{total:06d}.jpg",
                            quality=95
                        )

                    counts[label] += 1
                    total += 1

                except Exception as error:
                    invalid += 1
                    print(f"Invalid image: {error}")

    print(f"{split}: {total} images, {len(counts)} classes")

    return {
        "images": total,
        "classes": len(counts),
        "invalid_images": invalid,
        "class_distribution": dict(sorted(counts.items()))
    }


def main():
    metadata = {
        "dataset": "Stanford Cars",
        "image_size": list(IMAGE_SIZE),
        "num_classes": NUM_CLASSES,
        "train": process_split("train"),
        "test": process_split("test")
    }

    with open(OUTPUT_DIR / "metadata.json", "w") as file:
        json.dump(metadata, file, indent=4)

    print("Data pipeline completed successfully!")


if __name__ == "__main__":
    main()