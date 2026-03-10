# mnist-auto

Minimal CAEL sandbox for MNIST classification.

This project is designed for autonomous experimentation with a strict split between:
- fixed harness (`prepare.py`): data prep, deterministic split, evaluation
- mutable surface (`train.py`): model architecture and training strategy

## Quick start

```bash
cd mnist-auto
uv run prepare.py
uv run train.py
```

If `prepare.py` fails with TLS/certificate errors:

```bash
# preferred: provide your org/company CA bundle
MNIST_AUTO_CA_BUNDLE=/path/to/ca-bundle.pem uv run prepare.py

# last resort only (disables TLS verification)
MNIST_AUTO_INSECURE_SSL=1 uv run prepare.py
```

`train.py` runs for a fixed wall-clock budget and prints a summary:

```text
---
val_accuracy:     0.987600
training_seconds: 60.1
total_seconds:    64.3
peak_memory_mb:   512.3
num_steps:        421
num_params:       390346
device:           cuda
```

Higher `val_accuracy` is better.

## Autonomous loop

Use [`program.md`](/Users/pradeep.borado/misc/autoresearch/mnist-auto/program.md) as the agent policy. It defines:
- baseline run
- keep/discard rule
- `results.tsv` logging
- safe constraints for CAEL iteration
