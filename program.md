# mnist-auto CAEL program

This is an autonomous experimentation loop for MNIST.

## Setup

1. Use a fresh branch: `mnist-auto/<tag>`.
2. Confirm in-scope files:
   - `prepare.py` (immutable harness, do not modify)
   - `train.py` (mutable experiment file)
   - `results.tsv` (untracked log)
3. Ensure data exists; if not, run:
   - `uv run prepare.py`
4. Ensure `results.tsv` exists with this header:

```text
commit	val_accuracy	memory_mb	status	description
```

## Rules

- Run command: `uv run train.py > run.log 2>&1`
- Metric: `val_accuracy` (higher is better)
- Budget: fixed `TIME_BUDGET` from `prepare.py` (60 seconds)
- Keep if `val_accuracy` improves
- On ties, prefer lower memory / simpler code
- If worse, reset/discard and continue

## Allowed changes

- Edit only `train.py`
- Tune architecture, optimizer, lr schedule, and batch sizes

## Forbidden changes

- Do not modify `prepare.py`
- Do not modify evaluation logic or split seed
- Do not install new dependencies

## Logging

After each run, parse metrics from `run.log` and append one row:

```text
<commit>	<val_accuracy>	<memory_mb>	<keep|discard|crash>	<short description>
```

Use `0.000000` accuracy and `0.0` memory for crashes.
