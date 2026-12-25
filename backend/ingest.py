"""Read declarations from CSV, validate them and write reproducible CSV sources."""

import json
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd
from model import ORIGINS, PORTS, PRODUCTS, generate

REQUIRED = ["id", "day", "product", "origin", "port", "kg", "usd", "freight"]
LABELS = ["injected", "anomaly_type", "injection_factor"]
COLUMNS = REQUIRED + LABELS
CODES = {"day": 365, "product": len(PRODUCTS), "origin": len(ORIGINS), "port": len(PORTS)}


def write_source(path, size, seed, rate=0.04, chunk=2500):
    """Write a CSV plus the byte offset of every chunk, so workers can seek to their rows."""
    path = Path(path)
    offsets = []
    with path.open("wb") as out:
        out.write((",".join(COLUMNS) + "\n").encode())
        for part, offset in enumerate(range(0, size, chunk)):
            frame = generate(
                min(chunk, size - offset),
                np.random.default_rng([seed, part]),
                rate,
                offset,
            )
            offsets.append(out.tell())
            out.write(frame[COLUMNS].to_csv(header=False, index=False).encode())
        offsets.append(out.tell())
    index = dict(size=size, seed=seed, rate=rate, chunk=chunk, offsets=offsets)
    Path(f"{path}.index.json").write_text(json.dumps(index))
    return index


def validate(frame):
    """Return the usable rows and the number of rejected rows per rule."""
    missing = [c for c in REQUIRED if c not in frame]
    if missing:
        raise ValueError(f"Missing columns: {', '.join(missing)}")
    for column in REQUIRED:
        if frame[column].dtype == object:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
    values = frame[REQUIRED].to_numpy(dtype=float)
    bad = {"missing_or_not_numeric": ~np.isfinite(values).all(axis=1)}
    bad["not_positive"] = (frame[["kg", "usd", "freight"]] <= 0).any(axis=1).to_numpy()
    unknown = np.zeros(len(frame), dtype=bool)
    for column, limit in CODES.items():
        code = frame[column].to_numpy(dtype=float)
        unknown |= (code < 0) | (code >= limit) | (code != np.floor(code))
    bad["unknown_code"] = unknown & ~bad["missing_or_not_numeric"]
    bad["duplicate_id"] = frame["id"].duplicated().to_numpy() & ~bad["missing_or_not_numeric"]
    rejected = {rule: int(mask.sum()) for rule, mask in bad.items()}
    drop = np.logical_or.reduce(list(bad.values()))
    if drop.any():
        frame = frame[~drop].reset_index(drop=True)
    for column in ("id", *CODES):
        if frame[column].dtype != np.int64:
            frame[column] = frame[column].astype(np.int64)
    for column in LABELS:
        if column not in frame:
            frame[column] = None
    return frame[COLUMNS], rejected


def read_chunk(path, start, stop):
    """Parse one byte range written by write_source."""
    with open(path, "rb") as source:
        source.seek(start)
        return pd.read_csv(BytesIO(source.read(stop - start)), names=COLUMNS)


def read_batches(path, batch):
    with pd.read_csv(path, chunksize=batch) as reader:
        yield from reader
