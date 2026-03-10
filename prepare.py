"""
Fixed harness for mnist-auto.

Responsibilities:
- Download raw MNIST files to ~/.cache/mnist-auto/raw
- Build deterministic train/val split and cache tensors
- Provide dataloaders and evaluation metric

Do not modify during CAEL experiments.
"""

import argparse
import gzip
import os
import struct
import time
from typing import Tuple

import requests
import torch
from torch.utils.data import DataLoader, TensorDataset

# -----------------------------------------------------------------------------
# Fixed constants (immutable for fair comparisons)
# -----------------------------------------------------------------------------

TIME_BUDGET = 60
SPLIT_SEED = 1337
VAL_SIZE = 5_000
MNIST_MEAN = 0.1307
MNIST_STD = 0.3081
NUM_CLASSES = 10

try:
    import certifi
except ImportError:  # pragma: no cover - requests usually brings certifi
    certifi = None

CACHE_DIR = os.path.join(os.path.expanduser("~"), ".cache", "mnist-auto")
RAW_DIR = os.path.join(CACHE_DIR, "raw")
PROCESSED_DIR = os.path.join(CACHE_DIR, "processed")
SPLIT_FILE = os.path.join(PROCESSED_DIR, f"split_seed{SPLIT_SEED}_val{VAL_SIZE}.pt")

BASE_URLS = [
    "https://ossci-datasets.s3.amazonaws.com/mnist",
    "https://storage.googleapis.com/cvdf-datasets/mnist",
]
FILES = {
    "train_images": "train-images-idx3-ubyte.gz",
    "train_labels": "train-labels-idx1-ubyte.gz",
    "test_images": "t10k-images-idx3-ubyte.gz",
    "test_labels": "t10k-labels-idx1-ubyte.gz",
}


def _bool_env(name: str, default: bool = False) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "y", "on"}


def _resolve_verify():
    insecure = _bool_env("MNIST_AUTO_INSECURE_SSL", default=False)
    if insecure:
        try:
            requests.packages.urllib3.disable_warnings()  # type: ignore[attr-defined]
        except Exception:
            pass
        return False

    explicit_bundle = os.getenv("MNIST_AUTO_CA_BUNDLE")
    if explicit_bundle:
        return explicit_bundle

    if os.getenv("REQUESTS_CA_BUNDLE") or os.getenv("SSL_CERT_FILE"):
        return True

    if certifi is not None:
        return certifi.where()
    return True


def _download(filename: str, path: str, retries: int = 4) -> None:
    if os.path.exists(path):
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)

    verify = _resolve_verify()
    failures = []
    for attempt in range(1, retries + 1):
        for base_url in BASE_URLS:
            url = f"{base_url}/{filename}"
            try:
                resp = requests.get(url, timeout=30, verify=verify)
                resp.raise_for_status()
                tmp = path + ".tmp"
                with open(tmp, "wb") as f:
                    f.write(resp.content)
                os.replace(tmp, path)
                return
            except requests.RequestException as err:
                failures.append(f"{url}: {err}")

        if attempt < retries:
            time.sleep(2 ** attempt)

    hint = (
        "Download failed. If this is a custom CA environment, set "
        "MNIST_AUTO_CA_BUNDLE=/path/to/ca-bundle.pem. As a last resort only, use "
        "MNIST_AUTO_INSECURE_SSL=1."
    )
    raise RuntimeError(hint + "\n" + "\n".join(failures[-4:]))


def _parse_idx_images(path: str) -> torch.Tensor:
    with gzip.open(path, "rb") as f:
        data = f.read()
    magic, n, rows, cols = struct.unpack(">IIII", data[:16])
    if magic != 2051:
        raise ValueError(f"Invalid image file magic {magic} for {path}")
    images = torch.frombuffer(memoryview(data), dtype=torch.uint8, offset=16)
    images = images.clone().view(n, rows, cols).float() / 255.0
    images = images.unsqueeze(1)
    images = (images - MNIST_MEAN) / MNIST_STD
    return images


def _parse_idx_labels(path: str) -> torch.Tensor:
    with gzip.open(path, "rb") as f:
        data = f.read()
    magic, n = struct.unpack(">II", data[:8])
    if magic != 2049:
        raise ValueError(f"Invalid label file magic {magic} for {path}")
    labels = torch.frombuffer(memoryview(data), dtype=torch.uint8, offset=8)
    labels = labels.clone().long()
    if labels.numel() != n:
        raise ValueError(f"Label count mismatch in {path}")
    return labels


def prepare_data() -> None:
    os.makedirs(RAW_DIR, exist_ok=True)
    os.makedirs(PROCESSED_DIR, exist_ok=True)

    for filename in FILES.values():
        _download(filename, os.path.join(RAW_DIR, filename))

    if os.path.exists(SPLIT_FILE):
        return

    train_images = _parse_idx_images(os.path.join(RAW_DIR, FILES["train_images"]))
    train_labels = _parse_idx_labels(os.path.join(RAW_DIR, FILES["train_labels"]))
    test_images = _parse_idx_images(os.path.join(RAW_DIR, FILES["test_images"]))
    test_labels = _parse_idx_labels(os.path.join(RAW_DIR, FILES["test_labels"]))

    g = torch.Generator().manual_seed(SPLIT_SEED)
    perm = torch.randperm(train_images.size(0), generator=g)
    val_idx = perm[:VAL_SIZE]
    train_idx = perm[VAL_SIZE:]

    payload = {
        "train_images": train_images[train_idx].contiguous(),
        "train_labels": train_labels[train_idx].contiguous(),
        "val_images": train_images[val_idx].contiguous(),
        "val_labels": train_labels[val_idx].contiguous(),
        "test_images": test_images.contiguous(),
        "test_labels": test_labels.contiguous(),
    }
    torch.save(payload, SPLIT_FILE)


def _load_split() -> dict:
    if not os.path.exists(SPLIT_FILE):
        prepare_data()
    return torch.load(SPLIT_FILE, map_location="cpu")


def get_dataloaders(
    train_batch_size: int,
    eval_batch_size: int,
    num_workers: int = 2,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    data = _load_split()
    pin = torch.cuda.is_available()

    train_ds = TensorDataset(data["train_images"], data["train_labels"])
    val_ds = TensorDataset(data["val_images"], data["val_labels"])
    test_ds = TensorDataset(data["test_images"], data["test_labels"])

    train_loader = DataLoader(
        train_ds,
        batch_size=train_batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=num_workers,
        pin_memory=pin,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=eval_batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=num_workers,
        pin_memory=pin,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=eval_batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=num_workers,
        pin_memory=pin,
    )
    return train_loader, val_loader, test_loader


@torch.no_grad()
def evaluate_accuracy(model: torch.nn.Module, loader: DataLoader, device: torch.device) -> float:
    was_training = model.training
    model.eval()
    correct = 0
    total = 0

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        logits = model(images)
        pred = logits.argmax(dim=1)
        correct += (pred == labels).sum().item()
        total += labels.numel()

    if was_training:
        model.train()
    return correct / max(total, 1)


def count_parameters(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Prepare MNIST data for mnist-auto")
    _ = parser.parse_args()
    print(f"Cache directory: {CACHE_DIR}")
    prepare_data()
    split = _load_split()
    print("Prepared tensors:")
    print(f"  train: {tuple(split['train_images'].shape)}")
    print(f"  val:   {tuple(split['val_images'].shape)}")
    print(f"  test:  {tuple(split['test_images'].shape)}")
    print(f"Done. Fixed TIME_BUDGET={TIME_BUDGET}s")
