import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml


def setup_logging(log_file: str) -> logging.Logger:
    logger = logging.getLogger("mlops_job")
    logger.setLevel(logging.DEBUG)

    formatter = logging.Formatter(
        "%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S"
    )

    file_handler = logging.FileHandler(log_file, mode="w")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)

    return logger


def write_metrics(output_path: str, payload: dict, logger: logging.Logger):
    try:
        with open(output_path, "w") as f:
            json.dump(payload, f, indent=2)
        logger.info(f"Metrics written to {output_path}")
    except Exception as e:
        logger.error(f"Failed to write metrics file: {e}")


def load_config(config_path: str, logger: logging.Logger) -> dict:
    logger.info(f"Loading config from {config_path}")
    if not Path(config_path).exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
    if not isinstance(config, dict):
        raise ValueError("Config YAML must be a mapping/dict.")
    required = {"seed", "window", "version"}
    missing = required - set(config.keys())
    if missing:
        raise ValueError(f"Config missing required fields: {missing}")
    if not isinstance(config["seed"], int):
        raise ValueError(f"'seed' must be an integer, got {type(config['seed'])}")
    if not isinstance(config["window"], int) or config["window"] < 1:
        raise ValueError(f"'window' must be a positive integer, got {config['window']}")
    if not isinstance(config["version"], str):
        raise ValueError(f"'version' must be a string, got {type(config['version'])}")
    logger.info(
        f"Config loaded — seed={config['seed']}, window={config['window']}, version={config['version']}"
    )
    return config


def load_dataset(input_path: str, logger: logging.Logger) -> pd.DataFrame:
    logger.info(f"Loading dataset from {input_path}")
    if not Path(input_path).exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")
    try:
        df = pd.read_csv(input_path, quotechar='"', skipinitialspace=True)
    except Exception as e:
        raise ValueError(f"Invalid CSV format: {e}")
    if df.empty:
        raise ValueError("Input CSV is empty.")
    if "close" not in df.columns:
        raise ValueError(f"Required column 'close' not found. Columns present: {list(df.columns)}")
    logger.info(f"Dataset loaded — {len(df)} rows, columns: {list(df.columns)}")
    return df


def compute_signals(df: pd.DataFrame, window: int, logger: logging.Logger) -> pd.DataFrame:
    logger.info(f"Computing rolling mean with window={window}")
    df = df.copy()
    df["rolling_mean"] = df["close"].rolling(window=window).mean()
    
    valid_mask = df["rolling_mean"].notna()
    df["signal"] = np.nan
    df.loc[valid_mask, "signal"] = (
        df.loc[valid_mask, "close"] > df.loc[valid_mask, "rolling_mean"]
    ).astype(int)
    n_valid = valid_mask.sum()
    n_excluded = len(df) - n_valid
    logger.info(
        f"Rolling mean computed — {n_valid} valid rows, {n_excluded} rows excluded (NaN warm-up)"
    )
    logger.info("Signal generation complete — signal=1 where close > rolling_mean, else 0")
    return df


def main():
    parser = argparse.ArgumentParser(description="MLOps batch signal job")
    parser.add_argument("--input",    required=True, help="Path to input CSV")
    parser.add_argument("--config",   required=True, help="Path to config YAML")
    parser.add_argument("--output",   required=True, help="Path to output metrics JSON")
    parser.add_argument("--log-file", required=True, dest="log_file", help="Path to log file")
    args = parser.parse_args()

    logger = setup_logging(args.log_file)
    logger.info("=" * 60)
    logger.info("Job started")
    logger.info(f"Args: input={args.input}, config={args.config}, output={args.output}, log={args.log_file}")

    start_time = time.time()
    version = "unknown"

    try:
        # 1. Load + validate config
        config = load_config(args.config, logger)
        version = config["version"]
        seed    = config["seed"]
        window  = config["window"]

        # 2. Set seed for reproducibility
        np.random.seed(seed)
        logger.info(f"Random seed set: {seed}")

        # 3. Load + validate dataset
        df = load_dataset(args.input, logger)

        # 4. Compute rolling mean + signals
        df = compute_signals(df, window, logger)

        # 5. Compute metrics
        valid_signals = df["signal"].dropna()
        rows_processed = len(df)
        signal_rate    = round(float(valid_signals.mean()), 4)
        latency_ms     = round((time.time() - start_time) * 1000)

        logger.info(f"Metrics — rows_processed={rows_processed}, signal_rate={signal_rate}, latency_ms={latency_ms}ms")

        metrics = {
            "version":        version,
            "rows_processed": rows_processed,
            "metric":         "signal_rate",
            "value":          signal_rate,
            "latency_ms":     latency_ms,
            "seed":           seed,
            "status":         "success"
        }

        write_metrics(args.output, metrics, logger)
        print(json.dumps(metrics, indent=2))
        logger.info("Job completed successfully")
        logger.info("=" * 60)
        sys.exit(0)

    except Exception as exc:
        latency_ms = round((time.time() - start_time) * 1000)
        logger.error(f"Job failed: {exc}", exc_info=True)
        error_metrics = {
            "version":       version,
            "status":        "error",
            "error_message": str(exc)
        }
        write_metrics(args.output, error_metrics, logger)
        print(json.dumps(error_metrics, indent=2))
        logger.info("Job ended with error")
        logger.info("=" * 60)
        sys.exit(1)


if __name__ == "__main__":
    main()
