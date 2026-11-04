"""Data access for the MAMe dataset (256x256 version, layout in the README)."""

import csv
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset
from torchvision.io import ImageReadMode, decode_image
from torchvision.transforms import v2 as T
from torchvision.transforms.v2 import functional as F

DATA_DIR = Path(__file__).resolve().parent / "data"
# Committed only after gate G5, when the final models are fixed (invariant 2: the test set decides nothing).
UNLOCK_FILE = Path(__file__).resolve().parent / "TEST_UNLOCKED"
# Per-channel mean and standard deviation of the 20,300 training images on the [0, 1] scale (D-004), from
# channel_stats; used for every split. test_basics.py recomputes them where the images are.
MEAN = (0.619121, 0.586811, 0.541191)
STD = (0.263803, 0.262615, 0.264140)


def read_metadata(data_dir=DATA_DIR, toy=False):
    """Read MAMe_dataset.csv (MAMe_toy_dataset.csv with toy): return the rows (image path, class name, split) and the
    sorted class names.

    The CSV has "Woven fabric " with a trailing space, so the names are stripped;
    without that the class is silently lost when joined with MAMe_labels.csv.
    The toy set has every class, so its sorted names and class indices are those of the full set.
    """
    data_dir = Path(data_dir)
    with open(data_dir / ("MAMe_toy_dataset.csv" if toy else "MAMe_dataset.csv"), newline="", encoding="utf-8") as f:
        records = list(csv.DictReader(f))
    rows = [(data_dir / "data_256" / r["Image file"], r["Medium"].strip(), r["Subset"]) for r in records]
    class_names = sorted({name for _, name, _ in rows})
    return rows, class_names


def split_rows(split, data_dir=DATA_DIR, unlock_file=UNLOCK_FILE, toy=False):
    """Return (image path, class index) for every image of one official split; the test split only after gate G5."""
    if split not in ("train", "val", "test"):
        raise ValueError(f"unknown split {split!r}")
    if split == "test" and not Path(unlock_file).is_file():
        raise PermissionError("The test split is locked until gate G5 (invariant 2); see the README.")
    rows, class_names = read_metadata(data_dir, toy)
    index = {name: i for i, name in enumerate(class_names)}
    return [(path, index[name]) for path, name, subset in rows if subset == split]


def decode(paths):
    """Decode a list of JPEG files into one uint8 tensor N x 3 x 256 x 256."""
    return torch.stack([decode_image(str(path), mode=ImageReadMode.RGB) for path in paths])


def worker_start(workers):
    """How DataLoader workers start: from a fork server, not by fork() of the main process, whose threads (from torch
    and the loaders) make fork() unsafe; Python 3.12 warns that it may deadlock.
    Fork-server workers import the main module again, so a script that builds a loader with workers needs an
    `if __name__ == "__main__":` guard (train.py and evaluate.py have one)."""
    return "forkserver" if workers > 0 else None


def decoded_batches(paths, workers):
    """Batches of decoded images in the order of paths, decoded by `workers` processes."""
    return DataLoader(paths, batch_size=256, num_workers=workers, collate_fn=decode,
                      multiprocessing_context=worker_start(workers))


def load_images(paths, workers=8):
    """Decode every image of a split once into memory (the training split is 4.0 GB of uint8).

    Measured on ACC nodes (docs/course/lab-and-cluster.md): reading and decoding the files of the training split
    took 4 s (5,500 files/s) in one job and 21 s in another (48516723) with 20 cores, once per job; the loader then
    only augments and normalizes, and no epoch reads files again.
    """
    # In shared memory (/dev/shm), so the loader's workers receive a handle to these images, not a copy each.
    images = torch.empty(len(paths), 3, 256, 256, dtype=torch.uint8).share_memory_()
    start = 0
    for batch in decoded_batches(paths, workers):
        images[start : start + len(batch)] = batch
        start += len(batch)
    return images


def channel_stats(paths, workers=8):
    """Per-channel mean and standard deviation on the [0, 1] scale over all pixels of the images (MEAN, STD).

    The sums are taken over the uint8 values in integers, so the result is exact and independent of the batching.
    """
    total, squares = torch.zeros(3, dtype=torch.int64), torch.zeros(3, dtype=torch.int64)
    for batch in decoded_batches(paths, workers):
        total += batch.sum(dim=(0, 2, 3))
        squares += batch.int().square().sum(dim=(0, 2, 3))
    pixels = len(paths) * 256 * 256
    mean = total.double() / pixels
    std = (squares.double() / pixels - mean**2).sqrt()
    return tuple((mean / 255).tolist()), tuple((std / 255).tolist())


# D-004 training augmentation of a float image in [0, 1], before normalizing; no hue change.
AUGMENT = T.Compose([
    T.RandomHorizontalFlip(),
    T.RandomCrop(256, padding=16, padding_mode="reflect"),
    T.ColorJitter(brightness=0.2, contrast=0.2),  # factors drawn from [0.8, 1.2]
])


class Images(Dataset):
    """The decoded images of one split with their class indices, as normalized float images."""

    def __init__(self, images, labels, augment):
        self.images, self.labels, self.augment = images, labels, augment

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        image = F.to_dtype(self.images[index], torch.float32, scale=True)
        if self.augment:
            image = AUGMENT(image)
        return F.normalize(image, MEAN, STD), self.labels[index]


def make_loader(split, batch_size, *, augment=False, shuffle=False, workers=8, seed=0, data_dir=DATA_DIR, toy=False):
    """Batches (images, labels) of one split: images float32 B x 3 x 256 x 256 normalized with MEAN and STD, labels
    int64 class indices. The test split goes through split_rows, so it stays behind the lock."""
    paths, labels = zip(*split_rows(split, data_dir, toy=toy))
    dataset = Images(load_images(paths, workers), list(labels), augment)
    # The generator seeds the shuffle and the workers' random augmentation, so for a fixed seed and number of workers
    # every run sees the same batches (with workers=0 the augmentation uses torch's global generator).
    # The workers map the decoded images from shared memory; persistent workers keep them across epochs.
    return DataLoader(dataset, batch_size, shuffle=shuffle, generator=torch.Generator().manual_seed(seed),
                      num_workers=workers, multiprocessing_context=worker_start(workers),
                      pin_memory=torch.cuda.is_available(), persistent_workers=workers > 0)
