# MLOps Batch Signal Job — Primetrade.ai Round-0

This is my submission for the Round-0 technical assessment. The task was to build a small but production-ready MLOps pipeline in Python that reads OHLCV stock/crypto data, computes a rolling mean signal, and outputs structured metrics — all inside Docker.

I tried to keep the code clean and handle edge cases properly instead of just making it work on the happy path.

---

## What this does

1. Loads a config from `config.yaml` (seed, window size, version)
2. Reads `data.csv` — 10,000 rows of BTC OHLCV data
3. Computes rolling mean on the `close` column
4. Generates a binary signal — 1 if price is above the rolling mean, 0 if not
5. Writes metrics to `metrics.json` and logs everything to `run.log`
6. Runs both locally and inside Docker with a single command

---

## Project structure

```
.
├── run.py            # main pipeline script
├── config.yaml       # job configuration
├── data.csv          # input dataset (10,000 rows)
├── requirements.txt  # python dependencies
├── Dockerfile        # container setup
├── metrics.json      # sample output (successful run)
├── run.log           # sample logs (successful run)
└── README.md
```

---

## How to run locally

Make sure you have Python 3.9+ installed.

**Install dependencies:**
```bash
pip install -r requirements.txt
```

**Run the pipeline:**
```bash
python run.py --input data.csv --config config.yaml --output metrics.json --log-file run.log
```

All paths are passed through CLI arguments — nothing is hardcoded inside the script.

**Check the output:**
```bash
cat metrics.json
```

---

## Docker

I used `python:3.9-slim` as the base image to keep it lightweight.

**Build the image:**
```bash
docker build -t mlops-task .
```

**Run the container:**
```bash
docker run --rm mlops-task
```

The container includes `data.csv` and `config.yaml` at build time, runs the pipeline, prints the final metrics JSON to stdout, and exits with code 0 on success or non-zero on failure.

---

## Configuration

All job parameters are in `config.yaml`. Changing them doesn't require touching the code at all.

```yaml
seed: 42
window: 5
version: "v1"
```

| field | type | what it does |
|-------|------|--------------|
| seed | int | sets numpy random seed for reproducibility |
| window | int | rolling mean window size |
| version | string | tags the output metrics with pipeline version |

---

## Signal logic

For each row in the dataset:
- compute rolling mean of `close` over last `window` rows
- if `close > rolling_mean` → signal = 1
- else → signal = 0

The first `window-1` rows (4 rows when window=5) don't have enough history to compute a full rolling mean, so they produce NaN and are excluded from the signal calculation. I chose to exclude rather than fill because filling with partial means would make the early signals less reliable.

---

## Error handling

The pipeline handles these cases and writes an error `metrics.json` instead of just crashing:

- input file doesn't exist
- CSV is empty or unreadable
- `close` column is missing
- config file is missing or has wrong structure
- invalid types for seed, window, version

---

## Sample metrics.json (success)

```json
{
  "version": "v1",
  "rows_processed": 10000,
  "metric": "signal_rate",
  "value": 0.4991,
  "latency_ms": 83,
  "seed": 42,
  "status": "success"
}
```

## Sample metrics.json (error)

```json
{
  "version": "v1",
  "status": "error",
  "error_message": "Required column 'close' not found. Columns present: [...]"
}
```

---

## Reproducibility

Every run with the same `config.yaml` and `data.csv` will produce exact same output. The seed is set via `numpy.random.seed(seed)` before any processing starts, so results won't change between runs.

---

## Dependencies

```
pandas==2.0.3
numpy==1.24.4
PyYAML==6.0.1
```
