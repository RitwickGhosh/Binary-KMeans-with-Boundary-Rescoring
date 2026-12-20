"""
Dataset Loader + Model Inference (Embedding) Cache
==================================================
Prepares clustering datasets and precomputes per-(model, dataset) embeddings,
caching both to disk. This is the data-prep + inference stage only — all
binary-vs-float clustering, HAC, and speed-kernel benchmarking have been removed.

Datasets prepared:
  1. 20 Newsgroups (sklearn):            ~11k docs, 20 classes — general discussion
  2. ArxivClusteringS2S (mteb):          ~10k docs         — academic titles
  3. StackExchangeClustering (mteb):     ~10k docs         — SE forum titles
  4. RedditClusteringP2P (mteb):         ~10k docs         — social posts (title+body)

For each MTEB dataset we take the first split (per MTEB convention) and cap at
N_TARGET docs via stratified sub-sampling if larger. Labels are remapped to
consecutive integers in [0, n_classes).

Two independent caches:
  - Dataset cache    ./dataset_cache/{dataset}.pkl              (text + labels)
  - Embedding cache  ./emb_cache/{model}__{dataset}_n{N}.npy    (per model-dataset)

Both are resumable: rerun the script and anything already cached is skipped.
To force re-preparation delete the relevant .pkl / .npy file.

Output per dataset pkl is a dict with keys:
  'docs', 'labels', 'n_classes', 'class_names', 'description', 'name'
"""
import os
import gc
import time
import pickle
import numpy as np
from pathlib import Path

import torch
from sklearn.datasets import fetch_20newsgroups
from datasets import load_dataset
from sentence_transformers import SentenceTransformer


# ============================================================================
# Config
# ============================================================================
SEED = 42
N_TARGET = 10_000            # target dataset size (sub-sample if MTEB split larger)

DATASET_CACHE = Path("./dataset_cache")
EMB_CACHE = Path("./emb_cache")
DATASET_CACHE.mkdir(exist_ok=True)
EMB_CACHE.mkdir(exist_ok=True)

np.random.seed(SEED)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Device: {DEVICE}")
if DEVICE == "cuda":
    print(f"  CUDA device: {torch.cuda.get_device_name(0)}")
    print(f"  CUDA memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")


# ============================================================================
# HuggingFace authentication for gated models (EmbeddingGemma)
# ============================================================================
# Do NOT hardcode a token here — set it via the HF_TOKEN environment variable:
#   export HF_TOKEN=hf_xxx        (Linux/macOS)
#   setx   HF_TOKEN hf_xxx        (Windows)
HF_TOKEN = os.environ.get("HF_TOKEN", "")

if HF_TOKEN:
    os.environ["HF_TOKEN"] = HF_TOKEN
    try:
        from huggingface_hub import login
        login(token=HF_TOKEN, add_to_git_credential=False)
        print("HuggingFace authenticated.")
    except Exception as e:
        print(f"HF login warning: {e}")
else:
    print("No HF_TOKEN set — gated models (EmbeddingGemma) will be skipped/fail.")


# ============================================================================
# Models
# ============================================================================
MODELS = [
    {"name": "MiniLM-L6-v2",   "hf_id": "sentence-transformers/all-MiniLM-L6-v2",
     "trust_remote_code": False, "max_seq_len": 256, "batch_size": 128},
    {"name": "EmbeddingGemma", "hf_id": "google/embeddinggemma-300m",
     "trust_remote_code": False, "max_seq_len": 256, "batch_size": 64},
    {"name": "Qwen3-0.6B",     "hf_id": "Qwen/Qwen3-Embedding-0.6B",
     "trust_remote_code": True,  "max_seq_len": 256, "batch_size": 32},
    {"name": "BGE-M3",         "hf_id": "BAAI/bge-m3",
     "trust_remote_code": False, "max_seq_len": 256, "batch_size": 32},
    {"name": "mxbai-large-v1", "hf_id": "mixedbread-ai/mxbai-embed-large-v1",
     "trust_remote_code": False, "max_seq_len": 256, "batch_size": 32},
]


# ============================================================================
# Dataset helpers
# ============================================================================
def stratified_subsample(docs, labels, n_target, seed=42):
    """
    Sub-sample to ~n_target docs, preserving class proportions.

    Take min(n_target, len(docs)) total, allocated proportionally to class
    sizes. Avoids the strict-quota problem where small classes drag the total
    below n_target.
    """
    rng = np.random.default_rng(seed)
    labels = np.asarray(labels)
    if len(docs) <= n_target:
        return docs, labels
    unique, counts = np.unique(labels, return_counts=True)
    total = len(docs)
    quotas = np.maximum(1, np.round(counts * n_target / total).astype(int))
    while quotas.sum() > n_target:
        idx = quotas.argmax()
        quotas[idx] -= 1
    keep_idx = []
    for cls, quota in zip(unique, quotas):
        cls_idx = np.where(labels == cls)[0]
        n_take = min(quota, len(cls_idx))
        chosen = rng.choice(cls_idx, n_take, replace=False)
        keep_idx.extend(chosen.tolist())
    keep_idx = np.array(sorted(keep_idx))
    docs_out = [docs[i] for i in keep_idx]
    labels_out = labels[keep_idx]
    return docs_out, labels_out


def remap_labels_to_ints(labels):
    """Convert any label type (string, int) to consecutive integers [0..K-1]."""
    unique = sorted(set(labels))
    mapping = {v: i for i, v in enumerate(unique)}
    return np.array([mapping[l] for l in labels]), unique


# ============================================================================
# Dataset loaders
# ============================================================================
def load_20newsgroups():
    print("  Loading 20 Newsgroups from sklearn...")
    ng = fetch_20newsgroups(subset="train", remove=("headers", "footers", "quotes"),
                            random_state=SEED)
    docs, labels = [], []
    N_PER_CLASS = 1000
    for cls_idx in range(len(ng.target_names)):
        idxs = np.where(np.array(ng.target) == cls_idx)[0][:N_PER_CLASS]
        docs.extend([ng.data[i] for i in idxs])
        labels.extend([cls_idx] * len(idxs))
    docs = list(docs)
    labels = np.array(labels)
    keep = np.unique(labels)
    mask = np.isin(labels, keep)
    docs = [docs[i] for i in range(len(docs)) if mask[i]]
    labels = labels[mask]
    labels_int, class_names = remap_labels_to_ints(labels)
    return {
        "name": "20Newsgroups",
        "description": "20 Newsgroups subset (1000 per class, headers/footers/quotes removed)",
        "docs": docs,
        "labels": labels_int,
        "n_classes": len(class_names),
        "class_names": [str(c) for c in class_names],
    }


def load_mteb_clustering(hf_id, name, description, split_index=0,
                         n_target=N_TARGET, allow_concat=True):
    """
    Load an MTEB clustering dataset.

    MTEB clustering datasets are a sequence of splits, each with:
      - 'sentences': list of strings
      - 'labels':    list of (typically string) labels

    Take split[split_index], then sub-sample to ~n_target stratified by class.
    If allow_concat=True and the split is smaller than n_target, concatenate
    additional splits (deduplicated) to grow the corpus.
    """
    print(f"  Loading {hf_id} from HuggingFace...")
    ds = load_dataset(hf_id, split="test")
    print(f"    Found {len(ds)} splits in dataset")
    row = ds[split_index]
    docs_raw = list(row["sentences"])
    labels_raw = list(row["labels"])
    print(f"    Split {split_index}: {len(docs_raw)} docs, "
          f"{len(set(labels_raw))} unique labels")

    if allow_concat and len(docs_raw) < n_target and len(ds) > 1:
        print(f"    Split smaller than target N={n_target}; concatenating splits...")
        all_docs, all_labels = [], []
        seen_docs = set()
        n_splits_used = 0
        for i in range(len(ds)):
            split_docs = ds[i]["sentences"]
            split_labels = ds[i]["labels"]
            for d, l in zip(split_docs, split_labels):
                if d not in seen_docs:
                    seen_docs.add(d)
                    all_docs.append(d)
                    all_labels.append(l)
            n_splits_used = i + 1
            if len(all_docs) >= max(n_target, 12_000):
                break
        docs_raw = all_docs
        labels_raw = all_labels
        print(f"    Concatenated {n_splits_used} splits: "
              f"{len(docs_raw)} unique docs, {len(set(labels_raw))} classes")

    if len(docs_raw) > n_target:
        docs_raw, labels_raw_arr = stratified_subsample(docs_raw, labels_raw, n_target, SEED)
        labels_raw = labels_raw_arr.tolist()
        print(f"    Sub-sampled to {len(docs_raw)} docs "
              f"({len(set(labels_raw))} classes preserved)")

    labels_int, class_names = remap_labels_to_ints(labels_raw)
    return {
        "name": name,
        "description": description,
        "docs": list(docs_raw),
        "labels": labels_int,
        "n_classes": len(class_names),
        "class_names": [str(c) for c in class_names],
    }


DATASETS = [
    {"name": "20Newsgroups", "loader": load_20newsgroups, "kwargs": {}},
    {"name": "ArxivClusteringS2S", "loader": load_mteb_clustering, "kwargs": {
        "hf_id": "mteb/arxiv-clustering-s2s",
        "name": "ArxivClusteringS2S",
        "description": "Arxiv paper titles, clustered by main category",
        "split_index": 0, "n_target": N_TARGET}},
    {"name": "StackExchangeClustering", "loader": load_mteb_clustering, "kwargs": {
        "hf_id": "mteb/stackexchange-clustering",
        "name": "StackExchangeClustering",
        "description": "StackExchange titles, clustered by stackexchange (121 forums)",
        "split_index": 0, "n_target": N_TARGET}},
    {"name": "RedditClusteringP2P", "loader": load_mteb_clustering, "kwargs": {
        "hf_id": "mteb/reddit-clustering-p2p",
        "name": "RedditClusteringP2P",
        "description": "Reddit title+body posts, clustered by subreddit",
        "split_index": 0, "n_target": N_TARGET}},
]


# ============================================================================
# Dataset cache: prepare each dataset once
# ============================================================================
def prepare_dataset(spec):
    """Load a dataset from cache, or build it and cache to disk. Returns the dict."""
    name = spec["name"]
    cache_path = DATASET_CACHE / f"{name}.pkl"
    if cache_path.exists():
        with open(cache_path, "rb") as f:
            d = pickle.load(f)
        print(f"  [cache] {cache_path}  N={len(d['docs'])}, classes={d['n_classes']}")
        return d
    d = spec["loader"](**spec["kwargs"])
    with open(cache_path, "wb") as f:
        pickle.dump(d, f)
    unique, counts = np.unique(d["labels"], return_counts=True)
    print(f"  Done: N={len(d['docs'])}, classes={d['n_classes']}, "
          f"class sizes min={counts.min()} median={int(np.median(counts))} max={counts.max()}")
    print(f"  Saved to {cache_path}")
    return d


# ============================================================================
# Model inference: encode (with per model-dataset cache)
# ============================================================================
def encode_with_cache(model_info, docs_list, dataset_name):
    """
    Encode docs with the given model, caching the resulting float32 embedding
    matrix to ./emb_cache/{model}__{dataset}_n{N}.npy. Returns (emb, enc_time).
    Re-loads instantly from cache when present.
    """
    cache_name = f"{model_info['name']}__{dataset_name}_n{len(docs_list)}.npy"
    cache_path = EMB_CACHE / cache_name
    if cache_path.exists():
        print(f"  [cache] {cache_path}")
        return np.load(cache_path), 0.0

    print(f"  Loading model: {model_info['hf_id']}")
    t_load = time.perf_counter()
    kwargs = {"trust_remote_code": model_info.get("trust_remote_code", False),
              "device": DEVICE}
    model = SentenceTransformer(model_info["hf_id"], **kwargs)
    if model_info.get("max_seq_len"):
        model.max_seq_length = model_info["max_seq_len"]
    print(f"    loaded in {time.perf_counter()-t_load:.1f}s, "
          f"dim={model.get_sentence_embedding_dimension()}, "
          f"max_seq_len={model.max_seq_length}, dtype=fp32")

    batch_size = model_info.get("batch_size", 32)
    attempts = 0
    while True:
        attempts += 1
        print(f"  Encoding {len(docs_list)} docs on {DEVICE} (batch={batch_size})...")
        t0 = time.perf_counter()
        try:
            emb = model.encode(docs_list, batch_size=batch_size,
                               show_progress_bar=True, convert_to_numpy=True,
                               normalize_embeddings=True, device=DEVICE).astype(np.float32)
            break
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            if batch_size <= 4 or attempts >= 4:
                raise
            batch_size = max(4, batch_size // 2)
            print(f"    OOM, retrying with batch={batch_size}")
    enc_time = time.perf_counter() - t0
    np.save(cache_path, emb)
    print(f"  Encoded in {enc_time:.1f}s ({len(docs_list)/enc_time:.0f} docs/s), "
          f"shape={emb.shape}")

    del model
    gc.collect()
    if DEVICE == "cuda":
        torch.cuda.empty_cache()

    return emb, enc_time


# ============================================================================
# Main: prepare datasets, then encode every (model, dataset) pair
# ============================================================================
def main():
    # --- Stage 1: dataset caches ---
    print("Preparing clustering datasets")
    print("=" * 78)
    datasets_data = {}
    for spec in DATASETS:
        print(f"\n[{spec['name']}]")
        try:
            datasets_data[spec["name"]] = prepare_dataset(spec)
        except Exception as e:
            print(f"  !! FAILED: {type(e).__name__}: {e}")

    print("\n\n" + "=" * 78)
    print("DATASET CACHE SUMMARY")
    print("=" * 78)
    print(f"{'Dataset':<28} {'N docs':>8} {'Classes':>9} {'min/med/max class':>20}")
    print("-" * 78)
    for name, d in datasets_data.items():
        unique, counts = np.unique(d["labels"], return_counts=True)
        stats = f"{counts.min()}/{int(np.median(counts))}/{counts.max()}"
        print(f"{d['name']:<28} {len(d['docs']):>8} {d['n_classes']:>9} {stats:>20}")

    # --- Stage 2: embedding caches (cross-product) ---
    print("\n\n" + "=" * 78)
    print("MODEL INFERENCE / EMBEDDING CACHE")
    print(f"  {len(MODELS)} models x {len(datasets_data)} datasets "
          f"= {len(MODELS) * len(datasets_data)} cells")
    print("=" * 78)

    enc_times = {}
    for dataset_name, d in datasets_data.items():
        print("\n" + "#" * 78)
        print(f"# DATASET: {dataset_name}  (N={len(d['docs'])}, classes={d['n_classes']})")
        print("#" * 78)
        docs = d["docs"]
        for model_info in MODELS:
            print(f"\n  --- {model_info['name']} on {dataset_name} ---")
            try:
                _, enc_time = encode_with_cache(model_info, docs, dataset_name)
                enc_times[(model_info["name"], dataset_name)] = enc_time
            except Exception as e:
                err = str(e)
                if "gated repo" in err or "401" in err or "403" in err:
                    print(f"  !! Access denied for {model_info['name']} "
                          f"— accept terms on HF and set HF_TOKEN first")
                else:
                    print(f"  !! Encode failed: {type(e).__name__}: {err[:200]}")
                continue

    print("\n\n" + "=" * 78)
    print("ENCODING TIME SUMMARY (0.0s == loaded from cache)")
    print("=" * 78)
    for (m, ds), t in sorted(enc_times.items()):
        print(f"  {m:<16} {ds:<26} {t:8.1f}s")

    print(f"\nDataset caches under   {DATASET_CACHE}/")
    print(f"Embedding caches under {EMB_CACHE}/")
    print("Done.")


if __name__ == "__main__":
    main()
