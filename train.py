"""
Mutable experiment surface for mnist-auto.

Edit this file during CAEL runs:
- architecture
- optimizer
- learning-rate schedule
- batch size
"""

import time

import torch
import torch.nn as nn
import torch.nn.functional as F

from prepare import TIME_BUDGET, NUM_CLASSES, count_parameters, evaluate_accuracy, get_dataloaders

# -----------------------------------------------------------------------------
# Hyperparameters (edit freely)
# -----------------------------------------------------------------------------

TRAIN_BATCH_SIZE = 256
EVAL_BATCH_SIZE = 1024
NUM_WORKERS = 2

WIDTH = 48
HIDDEN = 160
DROPOUT = 0.10

LR = 3e-3
WEIGHT_DECAY = 5e-4

LOG_EVERY = 20


class ConvNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        w = WIDTH
        self.features = nn.Sequential(
            nn.Conv2d(1, w, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(w, w, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(w, 2 * w, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(2 * w, 2 * w, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(2 * w * 7 * 7, HIDDEN),
            nn.ReLU(inplace=True),
            nn.Dropout(DROPOUT),
            nn.Linear(HIDDEN, NUM_CLASSES),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        return self.classifier(x)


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

        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=amp_enabled):
            logits = model(images)
            loss = F.cross_entropy(logits, labels)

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
