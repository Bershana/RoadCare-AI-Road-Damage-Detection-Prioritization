"""Download a country-balanced, class-stratified, reproducible subset of RDD2022 from Hugging Face."""

from __future__ import annotations

import argparse
import json
import logging
import random
import shutil
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from roadcare.config import PROCESSED_DATA_DIR, RAW_DATA_DIR, SAMPLE_DATA_DIR
from roadcare.data_prep import prepare_dataset

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("download_rdd2022")

HF_BASE = "https://huggingface.co/datasets/dronefreak/RDD2022/resolve/main/data"

SPLIT_SHARDS = {
    "train": [f"shard_{i:03d}" for i in range(9)],
    "valid": ["shard_000", "shard_001"],
    "test": ["shard_000", "shard_001"],
}


def _build_session() -> requests.Session:
    session = requests.Session()
    retry = Retry(
        total=5,
        backoff_factor=1.0,
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods=["GET"],
    )
    adapter = HTTPAdapter(max_retries=retry, pool_connections=8, pool_maxsize=8)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    session.headers.update({"User-Agent": "RoadCareAI/1.0"})
    return session


_SESSION = _build_session()


def fetch_text(url: str) -> str:
    resp = _SESSION.get(url, timeout=30)
    resp.raise_for_status()
    return resp.text


def download_file(url: str, dest: Path) -> None:
    if dest.exists() and (dest.suffix == ".txt" or dest.stat().st_size > 0):
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    resp = _SESSION.get(url, timeout=45)
    resp.raise_for_status()
    dest.write_bytes(resp.content)


def _fetch_shard_entries(split: str, shard: str) -> list[tuple[str, dict]]:
    url = f"{HF_BASE}/images/{split}/{shard}/metadata.jsonl"
    logger.info("Fetching metadata: %s/%s", split, shard)
    raw = fetch_text(url)
    return [(shard, json.loads(line)) for line in raw.splitlines() if line.strip()]


def collect_stratified_entries(split: str, target_count: int, seed: int) -> list[tuple[str, dict]]:
    """Collect entries balanced across all countries and stratified across damage classes.

    Reads every shard in the split so country-grouped shards (e.g., Czech Republic in
    train/shard_001) are never omitted regardless of target_count.
    """
    shards_to_read = SPLIT_SHARDS[split]
    entries: list[tuple[str, dict]] = []
    with ThreadPoolExecutor(max_workers=min(4, len(shards_to_read))) as pool:
        for shard_entries in pool.map(lambda s: _fetch_shard_entries(split, s), shards_to_read):
            entries.extend(shard_entries)

    # Two-level bucketing: country -> damage category (rarest priority first)
    by_country: dict[str, dict[str, list[tuple[str, dict]]]] = defaultdict(lambda: defaultdict(list))
    for shard, row in entries:
        cats = row.get("objects", {}).get("category", [])
        country = row.get("country", "Unknown")
        if not cats:
            cat_key = "clean"
        elif "pothole" in cats:
            cat_key = "pothole"
        elif "alligator_crack" in cats:
            cat_key = "alligator"
        elif "transverse_crack" in cats:
            cat_key = "transverse"
        else:
            cat_key = "longitudinal"
        by_country[country][cat_key].append((shard, row))

    rng = random.Random(seed)
    countries = sorted(by_country.keys())
    cat_order = ["pothole", "alligator", "transverse", "longitudinal", "clean"]

    country_queues: dict[str, list[tuple[str, dict]]] = {}
    for country in countries:
        for cat_key in by_country[country]:
            rng.shuffle(by_country[country][cat_key])

        # Interleave categories within each country so every country contributes diverse damage & clean samples
        queue: list[tuple[str, dict]] = []
        idx = 0
        while True:
            added = False
            for cat_key in cat_order:
                bucket = by_country[country].get(cat_key, [])
                if idx < len(bucket):
                    queue.append(bucket[idx])
                    added = True
            if not added:
                break
            idx += 1
        country_queues[country] = queue

    # Round-robin across countries to guarantee every country has balanced representation
    selected: list[tuple[str, dict]] = []
    country_idx = 0
    while len(selected) < target_count:
        added_any = False
        for country in countries:
            if len(selected) >= target_count:
                break
            q = country_queues[country]
            if country_idx < len(q):
                selected.append(q[country_idx])
                added_any = True
        if not added_any:
            break
        country_idx += 1

    return selected


def download_split(split: str, entries: list[tuple[str, dict]], raw_dir: Path, workers: int = 4) -> None:
    tasks: list[tuple[str, Path]] = []
    for shard, row in entries:
        fname = row["file_name"]
        stem = Path(fname).stem
        img_url = f"{HF_BASE}/images/{split}/{shard}/{fname}"
        lbl_url = f"{HF_BASE}/labels/{split}/{shard}/{stem}.txt"
        tasks.append((img_url, raw_dir / "images" / split / fname))
        tasks.append((lbl_url, raw_dir / "labels" / split / f"{stem}.txt"))

    logger.info("Downloading %d images + labels for split '%s'...", len(entries), split)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(download_file, u, p) for u, p in tasks]
        for fut in as_completed(futures):
            fut.result()


def copy_streamlit_samples(processed_dir: Path, samples_dir: Path, max_samples: int = 8) -> None:
    test_img_dir = processed_dir / "images" / "test"
    test_lbl_dir = processed_dir / "labels" / "test"
    samples_img = samples_dir / "images"
    samples_lbl = samples_dir / "labels"
    samples_img.mkdir(parents=True, exist_ok=True)
    samples_lbl.mkdir(parents=True, exist_ok=True)

    scored: list[tuple[int, int, Path, Path]] = []
    for img_p in sorted(test_img_dir.glob("*.jpg")):
        lbl_p = test_lbl_dir / f"{img_p.stem}.txt"
        lines = [ln for ln in lbl_p.read_text(encoding="utf-8").splitlines() if ln.strip()] if lbl_p.exists() else []
        classes_present = {int(ln.split()[0]) for ln in lines}
        has_pothole = 1 if 3 in classes_present else 0
        scored.append((has_pothole, len(lines), img_p, lbl_p))

    scored.sort(key=lambda x: (x[0], x[1]), reverse=True)
    chosen = scored[: max_samples - 1]
    clean_frames = [item for item in scored if item[1] == 0]
    if clean_frames:
        chosen.append(clean_frames[0])

    for _, _, img_p, lbl_p in chosen[:max_samples]:
        shutil.copy2(img_p, samples_img / img_p.name)
        if lbl_p.exists():
            shutil.copy2(lbl_p, samples_lbl / lbl_p.name)


def main() -> None:
    parser = argparse.ArgumentParser(description="Download and prepare real RDD2022 subset.")
    parser.add_argument("--n-train", type=int, default=180)
    parser.add_argument("--n-val", type=int, default=60)
    parser.add_argument("--n-test", type=int, default=60)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--raw-dir", type=Path, default=RAW_DATA_DIR)
    parser.add_argument("--processed-dir", type=Path, default=PROCESSED_DATA_DIR)
    parser.add_argument("--test-only", action="store_true", help="Download only held-out test split for benchmarking.")
    parser.add_argument("--no-samples", action="store_true", help="Skip updating data/samples from test split.")
    parser.add_argument("--cleanup-raw", action="store_true", help="Remove raw download cache after preparation.")
    parser.add_argument("--dedup-hamming", type=int, default=3, help="Perceptual dHash Hamming threshold for near-duplicate removal.")
    args = parser.parse_args()

    if args.test_only:
        entries = collect_stratified_entries("test", args.n_test, seed=args.seed)
        download_split("test", entries, args.raw_dir)
        test_img_out = args.processed_dir / "images" / "test"
        test_lbl_out = args.processed_dir / "labels" / "test"
        test_img_out.mkdir(parents=True, exist_ok=True)
        test_lbl_out.mkdir(parents=True, exist_ok=True)
        for p in (args.raw_dir / "images" / "test").glob("*.jpg"):
            shutil.copy2(p, test_img_out / p.name)
        for p in (args.raw_dir / "labels" / "test").glob("*.txt"):
            shutil.copy2(p, test_lbl_out / p.name)
        shutil.rmtree(args.raw_dir, ignore_errors=True)
        return

    counts = {"train": args.n_train, "valid": args.n_val, "test": args.n_test}
    for split, count in counts.items():
        entries = collect_stratified_entries(split, count, seed=args.seed)
        download_split(split, entries, args.raw_dir)

    report = prepare_dataset(
        raw_dir=args.raw_dir,
        output_dir=args.processed_dir,
        seed=args.seed,
        preserve_existing_splits=True,
        dedup_hamming_threshold=args.dedup_hamming,
    )
    if not args.no_samples:
        copy_streamlit_samples(args.processed_dir, SAMPLE_DATA_DIR, max_samples=8)
    if args.cleanup_raw:
        shutil.rmtree(args.raw_dir, ignore_errors=True)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
