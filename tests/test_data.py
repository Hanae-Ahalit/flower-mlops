"""Tests for the data pipeline: download, split, augmentation and loading."""

import shutil
import tarfile
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from flower import data

CLASSES = ["daisy", "roses"]
PER_CLASS = 20
RATIOS = {"train": 0.7, "val": 0.15, "test": 0.15}


@pytest.fixture
def raw_dataset(tmp_path) -> Path:
    """Create a fake raw dataset: 2 classes with 20 small images each."""
    rng = np.random.default_rng(0)
    root = tmp_path / "flower_photos"
    for name in CLASSES:
        (root / name).mkdir(parents=True)
        for i in range(PER_CLASS):
            pixels = rng.integers(0, 255, (40, 40, 3), dtype=np.uint8)
            Image.fromarray(pixels).save(root / name / f"{name}_{i}.jpg")
    (root / "daisy" / "notes.txt").write_text("not an image")
    return root


def count(split: Path, subset: str, name: str) -> int:
    """Count the jpg files of one class in one subset."""
    return len(list((split / subset / name).glob("*.jpg")))


def test_list_images_ignores_non_images(raw_dataset):
    """Only image files are listed, sorted by name."""
    files = data.list_images(raw_dataset / "daisy")
    assert len(files) == PER_CLASS
    assert all(f.suffix == ".jpg" for f in files)
    assert files == sorted(files)


def test_split_sizes(raw_dataset, tmp_path):
    """Each class is split 70/15/15."""
    split = data.split_dataset(raw_dataset, str(tmp_path / "split"), RATIOS, seed=1)
    for name in CLASSES:
        assert count(split, "train", name) == 14
        assert count(split, "val", name) == 3
        assert count(split, "test", name) == 3


def test_split_has_no_overlap(raw_dataset, tmp_path):
    """No image is in two subsets, and no image is lost (no leakage)."""
    split = data.split_dataset(raw_dataset, str(tmp_path / "split"), RATIOS, seed=1)
    names = {
        subset: {p.name for p in (split / subset).rglob("*.jpg")}
        for subset in ("train", "val", "test")
    }
    assert names["train"].isdisjoint(names["val"])
    assert names["train"].isdisjoint(names["test"])
    assert names["val"].isdisjoint(names["test"])
    union = names["train"] | names["val"] | names["test"]
    assert len(union) == len(CLASSES) * PER_CLASS


def test_split_is_reproducible(raw_dataset, tmp_path):
    """The same seed gives the same split."""
    first = data.split_dataset(raw_dataset, str(tmp_path / "a"), RATIOS, seed=5)
    second = data.split_dataset(raw_dataset, str(tmp_path / "b"), RATIOS, seed=5)
    for subset in ("train", "val", "test"):
        a = sorted(p.name for p in (first / subset).rglob("*.jpg"))
        b = sorted(p.name for p in (second / subset).rglob("*.jpg"))
        assert a == b


def test_split_replaces_existing_folder(raw_dataset, tmp_path):
    """Running the split again removes the old result first."""
    target = tmp_path / "split"
    data.split_dataset(raw_dataset, str(target), RATIOS, seed=1)
    (target / "train" / "daisy" / "stale_aug0.jpg").write_text("old")
    data.split_dataset(raw_dataset, str(target), RATIOS, seed=1)
    assert not (target / "train" / "daisy" / "stale_aug0.jpg").exists()


def test_build_augmentation_keeps_target_size():
    """The augmentation pipeline outputs the requested height and width."""
    augmentation = data.build_augmentation(32, 24)
    batch = np.random.uniform(0, 255, (1, 52, 44, 3)).astype("float32")
    output = augmentation(batch, training=True)
    assert tuple(output.shape) == (1, 32, 24, 3)


def test_augment_only_changes_train_folder(raw_dataset, tmp_path):
    """Augmented copies are written to train only, val and test stay clean."""
    split = data.split_dataset(raw_dataset, str(tmp_path / "split"), RATIOS, seed=1)
    written = data.augment_train_set(split / "train", 1, 32, 32, seed=1)
    assert written == len(CLASSES) * 14

    augmented = list((split / "train").rglob("*_aug0.jpg"))
    assert len(augmented) == written
    assert Image.open(augmented[0]).size == (32, 32)
    assert not list((split / "val").rglob("*_aug*"))
    assert not list((split / "test").rglob("*_aug*"))


def test_load_datasets(raw_dataset, tmp_path):
    """The three datasets load with the right image shape and class names."""
    split = data.split_dataset(raw_dataset, str(tmp_path / "split"), RATIOS, seed=1)
    train, val, test, class_names = data.load_datasets(str(split), 32, 32, 4, seed=1)
    assert class_names == CLASSES
    images, labels = next(iter(train))
    assert tuple(images.shape[1:]) == (32, 32, 3)
    assert len(labels) <= 4
    assert val.cardinality().numpy() > 0
    assert test.cardinality().numpy() > 0


def test_download_extracts_archive(tmp_path, monkeypatch):
    """The archive is downloaded, extracted and removed (download is faked)."""
    source = tmp_path / "src" / "flower_photos" / "daisy"
    source.mkdir(parents=True)
    Image.new("RGB", (10, 10)).save(source / "a.jpg")
    archive = tmp_path / "fake.tgz"
    with tarfile.open(archive, "w:gz") as tar:
        tar.add(tmp_path / "src" / "flower_photos", arcname="flower_photos")

    monkeypatch.setattr(
        data.urllib.request,
        "urlretrieve",
        lambda url, destination: shutil.copy(archive, destination),
    )
    root = data.download_flowers_data("http://example.com/x.tgz", str(tmp_path / "raw"))
    assert (root / "daisy" / "a.jpg").exists()
    assert not (tmp_path / "raw" / "flower_photos.tgz").exists()


def test_download_skipped_when_data_exists(tmp_path, monkeypatch):
    """Existing data is reused, nothing is downloaded."""
    (tmp_path / "raw" / "flower_photos").mkdir(parents=True)

    def fail(*args, **kwargs):
        raise AssertionError("should not download")

    monkeypatch.setattr(data.urllib.request, "urlretrieve", fail)
    root = data.download_flowers_data("http://example.com/x.tgz", str(tmp_path / "raw"))
    assert root == tmp_path / "raw" / "flower_photos"
