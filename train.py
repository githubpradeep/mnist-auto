"""
Mutable experiment surface for mnist-auto.

Edit this file during CAEL runs:
- architecture
- optimizer
- learning-rate schedule
- batch size
"""

import math
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

from prepare import (
    MNIST_MEAN,
    MNIST_STD,
    NUM_CLASSES,
    TIME_BUDGET,
    count_parameters,
    evaluate_accuracy,
    get_dataloaders,
)

# -----------------------------------------------------------------------------
# Hyperparameters (edit freely)
# -----------------------------------------------------------------------------

TRAIN_BATCH_SIZE = 192
EVAL_BATCH_SIZE = 2048
NUM_WORKERS = 2

WIDTH = 32
HEAD_WIDTH = 96
DROPOUT = 0.00

LR = 4e-3
MIN_LR = 4e-4
WEIGHT_DECAY = 7e-4
LABEL_SMOOTHING = 0.00
WARMUP_FRAC = 0.10
SHIFT_PIXELS = 1

LOG_EVERY = 20


class ConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False)
        self.bn = nn.BatchNorm2d(out_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.relu(self.bn(self.conv(x)), inplace=True)


class ConvNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        w = WIDTH
        self.features = nn.Sequential(
            ConvBlock(1, w),
            ConvBlock(w, w),
            nn.MaxPool2d(2),
            ConvBlock(w, 2 * w),
            ConvBlock(2 * w, 2 * w),
            nn.MaxPool2d(2),
            ConvBlock(2 * w, 3 * w),
            nn.AdaptiveAvgPool2d(1),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(3 * w, HEAD_WIDTH),
            nn.ReLU(inplace=True),
            nn.Dropout(DROPOUT),
            nn.Linear(HEAD_WIDTH, NUM_CLASSES),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        return self.classifier(x)


def apply_batch_shift(images: torch.Tensor) -> torch.Tensor:
    if SHIFT_PIXELS <= 0:
        return images
    shift_x = int(torch.randint(-SHIFT_PIXELS, SHIFT_PIXELS + 1, ()).item())
    shift_y = int(torch.randint(-SHIFT_PIXELS, SHIFT_PIXELS + 1, ()).item())
    if shift_x == 0 and shift_y == 0:
        return images

    pad_value = -MNIST_MEAN / MNIST_STD
    padded = F.pad(images, (SHIFT_PIXELS, SHIFT_PIXELS, SHIFT_PIXELS, SHIFT_PIXELS), value=pad_value)
    x0 = SHIFT_PIXELS + shift_x
    y0 = SHIFT_PIXELS + shift_y
    return padded[:, :, y0 : y0 + images.size(2), x0 : x0 + images.size(3)]


def set_lr(optimizer: torch.optim.Optimizer, progress: float) -> None:
    progress = min(max(progress, 0.0), 1.0)
    if progress < WARMUP_FRAC:
        scale = progress / max(WARMUP_FRAC, 1e-8)
        lr = MIN_LR + scale * (LR - MIN_LR)
    else:
        cosine_progress = (progress - WARMUP_FRAC) / max(1.0 - WARMUP_FRAC, 1e-8)
        lr = MIN_LR + 0.5 * (LR - MIN_LR) * (1.0 + math.cos(math.pi * cosine_progress))
    for group in optimizer.param_groups:
        group["lr"] = lr


def main() -> None:
    t_start = time.time()

    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_enabled = device.type == "cuda"

    train_loader, val_loader, test_loader = get_dataloaders(
        train_batch_size=TRAIN_BATCH_SIZE,
        eval_batch_size=EVAL_BATCH_SIZE,
        num_workers=NUM_WORKERS,
    )

    model = ConvNet().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)

    print(f"Device: {device}")
    print(f"Time budget: {TIME_BUDGET}s")
    print(f"Train batch size: {TRAIN_BATCH_SIZE}")
    print(f"Num params: {count_parameters(model):,}")

    model.train()
    training_seconds = 0.0
    step = 0
    epoch = 0
    data_iter = iter(train_loader)

    while training_seconds < TIME_BUDGET:
        t0 = time.time()

        try:
            images, labels = next(data_iter)
        except StopIteration:
            data_iter = iter(train_loader)
            epoch += 1
            images, labels = next(data_iter)

        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        images = apply_batch_shift(images)

        set_lr(optimizer, training_seconds / TIME_BUDGET)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=amp_enabled):
            logits = model(images)
            loss = F.cross_entropy(logits, labels, label_smoothing=LABEL_SMOOTHING)

        if not torch.isfinite(loss):
            print("FAIL")
            raise SystemExit(1)

        loss.backward()
        optimizer.step()

        if amp_enabled:
            torch.cuda.synchronize()

        dt = time.time() - t0
        training_seconds += dt
        step += 1

        if step % LOG_EVERY == 0:
            progress = min(training_seconds / TIME_BUDGET, 1.0)
            print(
                f"step {step:05d} ({100*progress:5.1f}%) | "
                f"loss: {loss.item():.4f} | "
                f"dt: {1000*dt:.0f}ms | "
                f"epoch: {epoch} | "
                f"remaining: {max(0.0, TIME_BUDGET - training_seconds):.1f}s"
            )

    val_accuracy = evaluate_accuracy(model, val_loader, device)
    test_accuracy = evaluate_accuracy(model, test_loader, device)

    t_end = time.time()
    peak_memory_mb = (
        torch.cuda.max_memory_allocated() / (1024 * 1024) if amp_enabled else 0.0
    )

    print("---")
    print(f"val_accuracy:     {val_accuracy:.6f}")
    print(f"test_accuracy:    {test_accuracy:.6f}")
    print(f"training_seconds: {training_seconds:.1f}")
    print(f"total_seconds:    {t_end - t_start:.1f}")
    print(f"peak_memory_mb:   {peak_memory_mb:.1f}")
    print(f"num_steps:        {step}")
    print(f"num_params:       {count_parameters(model)}")
    print(f"device:           {device}")


if __name__ == "__main__":
    main()
