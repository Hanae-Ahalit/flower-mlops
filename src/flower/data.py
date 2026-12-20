"""Data pipeline: download, split, augment and load the flower photos dataset."""

import random
import shutil
import tarfile
import urllib.request
from pathlib import Path

import hydra
import numpy as np
import tensorflow as tf
from omegaconf import DictConfig
from PIL import Image
from tensorflow import keras
from tensorflow.keras import layers

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}
LOAD_MARGIN = 20  # extra pixels so RandomCrop has room to crop


def download_flowers_data(url: str, raw_dir: str) -> Path:
    """Download and extract the flower photos archive.

    Args:
        url: Location of the .tgz archive.
        raw_dir: Folder where the data is stored.

    Returns:
        Path to the folder that contains one subfolder per flower class.
    """
    raw_path = Path(raw_dir)
    class_root = raw_path / "flower_photos"
    if class_root.exists():
        print(f"Raw data already present at {class_root}")
        return class_root

    raw_path.mkdir(parents=True, exist_ok=True)
    archive = raw_path / "flower_photos.tgz"
    print("Downloading dataset...")
    urllib.request.urlretrieve(url, archive)
    with tarfile.open(archive) as tar:
        tar.extractall(raw_path, filter="data")
    archive.unlink()
    return class_root


def list_images(class_dir: Path) -> list:
    """Return a sorted list of image files in a class folder."""
    return sorted(p for p in class_dir.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)


def split_dataset(class_root: Path, split_dir: str, ratios: dict, seed: int) -> Path:
    """Split the ORIGINAL images into train/val/test folders.

    The split happens per class with a fixed seed, so it is reproducible and
    every class is represented in every subset.

    Args:
        class_root: Folder with one subfolder per class.
        split_dir: Output folder for the train/val/test structure.
        ratios: Dict with the keys "train", "val" and "test".
        seed: Random seed for shuffling.

    Returns:
        Path to the split folder.
    """
    split_path = Path(split_dir)
    if split_path.exists():
        shutil.rmtree(split_path)

    rng = random.Random(seed)
    for class_dir in sorted(d for d in class_root.iterdir() if d.is_dir()):
        images = list_images(class_dir)
        rng.shuffle(images)

        n_train = int(len(images) * ratios["train"])
        n_val = int(len(images) * ratios["val"])
        subsets = {
            "train": images[:n_train],
            "val": images[n_train:n_train + n_val],
            "test": images[n_train + n_val:],
        }
        for subset, files in subsets.items():
            target = split_path / subset / class_dir.name
            target.mkdir(parents=True, exist_ok=True)
            for file in files:
                shutil.copy2(file, target / file.name)

    print(f"Split dataset written to {split_path}")
    return split_path


def build_augmentation(height: int, width: int) -> keras.Sequential:
    """Create the augmentation pipeline (applied to training images only)."""
    return keras.Sequential(
        [
            layers.RandomFlip("horizontal"),
            layers.RandomRotation(0.2),
            layers.RandomZoom(0.2),
            layers.RandomContrast(0.2),
            layers.RandomBrightness(0.2, value_range=(0, 255)),
            layers.RandomCrop(height, width),
        ],
        name="data_augmentation",
    )


def augment_train_set(
    train_dir: Path, copies_per_image: int, height: int, width: int, seed: int
) -> int:
    """Add randomly augmented copies of every training image.

    Only the train folder is touched, so validation and test stay clean.

    Args:
        train_dir: The train folder created by split_dataset.
        copies_per_image: Number of augmented copies per original image.
        height: Target image height.
        width: Target image width.
        seed: Random seed for reproducible augmentation.

    Returns:
        Number of augmented images written.
    """
    keras.utils.set_random_seed(seed)
    augmentation = build_augmentation(height, width)
    load_size = (width + LOAD_MARGIN, height + LOAD_MARGIN)
    written = 0

    for class_dir in sorted(d for d in train_dir.iterdir() if d.is_dir()):
        for image_path in list_images(class_dir):
            image = Image.open(image_path).convert("RGB").resize(load_size)
            batch = np.expand_dims(np.array(image, dtype="float32"), axis=0)
            for i in range(copies_per_image):
                result = augmentation(batch, training=True).numpy()[0]
                result = np.clip(result, 0, 255).astype("uint8")
                out_name = f"{image_path.stem}_aug{i}.jpg"
                Image.fromarray(result).save(class_dir / out_name)
                written += 1

    print(f"Wrote {written} augmented training images")
    return written


def load_datasets(split_dir: str, height: int, width: int, batch_size: int, seed: int):
    """Load train, validation and test sets from the split folder.

    Returns:
        Tuple (train_set, val_set, test_set, class_names).
    """
    split_path = Path(split_dir)
    common = {"image_size": (height, width), "batch_size": batch_size}
    train_set = keras.utils.image_dataset_from_directory(
        split_path / "train", shuffle=True, seed=seed, **common
    )
    val_set = keras.utils.image_dataset_from_directory(
        split_path / "val", shuffle=False, **common
    )
    test_set = keras.utils.image_dataset_from_directory(
        split_path / "test", shuffle=False, **common
    )
    return train_set, val_set, test_set, train_set.class_names


@hydra.main(config_path="../../conf", config_name="config", version_base=None)
def main(cfg: DictConfig) -> None:
    """Run the full data preparation: download, split, augment."""
    class_root = download_flowers_data(cfg.data.url, cfg.data.raw_dir)
    split_path = split_dataset(
        class_root, cfg.data.split_dir, dict(cfg.data.split), cfg.seed
    )
    augment_train_set(
        split_path / "train",
        cfg.data.copies_per_image,
        cfg.data.height,
        cfg.data.width,
        cfg.seed,
    )


if __name__ == "__main__":
    main()