"""Labeled-data loading for calibration and evaluation.

- HC3 (Hello-SimpleAI/HC3): human vs ChatGPT answer pairs. The repo uses a
  legacy loading script, so we read all.jsonl directly.
- RAID (liamdugan/raid): train.csv is ~12 GB, so we sample random byte ranges
  via HTTP Range requests and keep rows that survive CSV validation. This
  trades perfect uniformity for not downloading 12 GB; the sample is cached
  so fit and evaluate see identical data.

Rows are dicts: {"text", "label" (1=AI), "source", "generator"}.
The train/test split is deterministic by text hash so it never leaks
across script runs.
"""

import csv
import hashlib
import io
import json
import random
from pathlib import Path

import httpx
from huggingface_hub import hf_hub_download

DATA_DIR = Path("data")
MIN_WORDS = 60
RAID_URL = "https://huggingface.co/datasets/liamdugan/raid/resolve/main/train.csv"
RAID_COLUMNS = 11
# The CSV is sorted, so one contiguous slice covers a single generator's run.
# Many small slices at random offsets give generator/domain diversity.
RAID_SLICE_BYTES = 600_000


def _ok(text: str) -> bool:
    return isinstance(text, str) and len(text.split()) >= MIN_WORDS


def load_hc3(limit: int, seed: int = 42) -> list[dict]:
    path = hf_hub_download("Hello-SimpleAI/HC3", "all.jsonl", repo_type="dataset")
    rows: list[dict] = []
    with open(path) as f:
        for line in f:
            rec = json.loads(line)
            for answer in rec.get("human_answers", []):
                if _ok(answer):
                    rows.append(
                        {"text": answer, "label": 0, "source": "hc3", "generator": "human"}
                    )
            for answer in rec.get("chatgpt_answers", []):
                if _ok(answer):
                    rows.append(
                        {"text": answer, "label": 1, "source": "hc3", "generator": "chatgpt"}
                    )
    random.Random(seed).shuffle(rows)
    # Balance classes before truncating.
    human = [r for r in rows if r["label"] == 0]
    ai = [r for r in rows if r["label"] == 1]
    per_class = min(len(human), len(ai), limit // 2)
    return human[:per_class] + ai[:per_class]


def _parse_raid_slice(blob: bytes) -> list[dict]:
    """Parse rows from a mid-file CSV slice; quote-misframed rows are dropped
    by validation (column count, uuid-shaped id, plausible model name)."""
    text = blob.decode("utf-8", errors="ignore")
    text = text[text.find("\n") + 1 :]  # drop the partial first line
    rows = []
    try:
        for row in csv.reader(io.StringIO(text)):
            if len(row) != RAID_COLUMNS:
                continue
            rid, model, attack, domain, generation = row[0], row[3], row[6], row[7], row[10]
            if len(rid) != 36 or rid.count("-") != 4:
                continue
            if not model or not model.replace("-", "").replace(".", "").isalnum():
                continue
            if not _ok(generation):
                continue
            rows.append(
                {
                    "text": generation,
                    "label": 0 if model == "human" else 1,
                    "source": "raid",
                    "generator": model,
                    "attack": attack,
                    "domain": domain,
                }
            )
    except csv.Error:
        pass
    return rows


def load_raid_sample(limit: int, seed: int = 42, cache: Path | None = None) -> list[dict]:
    cache = cache or DATA_DIR / "raid_sample.jsonl"
    if cache.exists():
        rows = [json.loads(line) for line in cache.read_text().splitlines()]
        if len(rows) >= limit:
            return rows[:limit]

    rng = random.Random(seed)
    with httpx.Client(follow_redirects=True, timeout=60) as client:
        head = client.head(RAID_URL)
        size = int(head.headers.get("x-linked-size") or head.headers["content-length"])

        rows: list[dict] = []
        seen: set[str] = set()
        attempts = 0
        # Oversample slices: many rows fail validation or get deduped.
        max_attempts = max(30, limit // 40)
        while attempts < max_attempts:
            offset = rng.randrange(0, size - RAID_SLICE_BYTES)
            resp = client.get(
                RAID_URL,
                headers={"Range": f"bytes={offset}-{offset + RAID_SLICE_BYTES}"},
            )
            attempts += 1
            for row in _parse_raid_slice(resp.content):
                key = hashlib.sha256(row["text"].encode()).hexdigest()
                if key in seen:
                    continue
                seen.add(key)
                rows.append(row)

    rng.shuffle(rows)
    # RAID is heavily AI-skewed; cap AI rows at 2x human so the combined
    # dataset stays roughly balanced once HC3 is added.
    human = [r for r in rows if r["label"] == 0]
    ai = [r for r in rows if r["label"] == 1]
    rows = human + ai[: max(len(ai) // 4, 2 * len(human))]
    rng.shuffle(rows)
    rows = rows[:limit]

    cache.parent.mkdir(parents=True, exist_ok=True)
    with open(cache, "w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    return rows


def load_rows(dataset: str, limit: int, seed: int = 42) -> list[dict]:
    rows: list[dict] = []
    if dataset in ("hc3", "both"):
        rows += load_hc3(limit, seed)
    if dataset in ("raid", "both"):
        rows += load_raid_sample(limit, seed)
    # Dedupe across sources.
    seen: set[str] = set()
    out = []
    for row in rows:
        key = hashlib.sha256(row["text"].encode()).hexdigest()
        if key not in seen:
            seen.add(key)
            row["hash"] = key
            out.append(row)
    return out


def is_test_row(row: dict, test_frac: float = 0.2) -> bool:
    """Deterministic hash split — stable across runs and scripts."""
    return int(row["hash"][:8], 16) % 100 < test_frac * 100


class FeatureCache:
    """sha256(text) -> feature dict, per Binoculars profile. Append-only JSONL."""

    def __init__(self, profile: str):
        self.path = DATA_DIR / f"feature_cache_{profile}.jsonl"
        self._cache: dict[str, dict] = {}
        if self.path.exists():
            for line in self.path.read_text().splitlines():
                rec = json.loads(line)
                self._cache[rec["hash"]] = rec["features"]

    def get(self, text_hash: str) -> dict | None:
        return self._cache.get(text_hash)

    def put_many(self, items: list[tuple[str, dict]]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "a") as f:
            for text_hash, features in items:
                if text_hash in self._cache:
                    continue
                self._cache[text_hash] = features
                f.write(json.dumps({"hash": text_hash, "features": features}) + "\n")


def extract_features_cached(rows: list[dict], binoculars, classifier, profile: str) -> list[dict]:
    """Features for every row, computing only cache misses (batched)."""
    from app.ensemble import batch_extract_features

    cache = FeatureCache(profile)
    missing = [r for r in rows if cache.get(r["hash"]) is None]
    if missing:
        print(f"Extracting features for {len(missing)} texts ({len(rows) - len(missing)} cached)")
        BATCH = 200
        for i in range(0, len(missing), BATCH):
            chunk = missing[i : i + BATCH]
            features = batch_extract_features(binoculars, classifier, [r["text"] for r in chunk])
            cache.put_many(
                [(r["hash"], feats) for r, feats in zip(chunk, features, strict=True)]
            )
            print(f"  {min(i + BATCH, len(missing))}/{len(missing)}")
    return [cache.get(r["hash"]) for r in rows]
