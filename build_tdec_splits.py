#!/usr/bin/env python3
import argparse
import json
import random
from pathlib import Path
from typing import List, Tuple, Union

import numpy as np
from datasets import Dataset, DatasetDict, Features, Sequence, Value
from datasets.utils.logging import set_verbosity_warning
from huggingface_hub import login
from transformers import AutoTokenizer

set_verbosity_warning()

# -------------------------
# Common schema for ALL splits
# -------------------------
COMMON_FEATURES = Features(
    {
        # TDEC-specific fields
        "prefix_text": Value("string"),
        "suffix_text": Value("string"),
        "prefix_ids": Sequence(Value("int32")),
        "suffix_ids": Sequence(Value("int32")),
        "tdec_index": Value("int32"),
        # Retain (WikiText) fields
        "text": Value("string"),
        "input_ids": Sequence(Value("int32")),
        "n_tokens": Value("int32"),
        # Shared
        "source": Value("string"),
    }
)


def _forget_defaults_for_retain_fields():
    return {"text": "", "input_ids": [], "n_tokens": 0}


def _retain_defaults_for_forget_fields():
    return {
        "prefix_text": "",
        "suffix_text": "",
        "prefix_ids": [],
        "suffix_ids": [],
        "tdec_index": -1,
    }


# -------------------------
# Streaming WikiText generator (picklable)
# -------------------------
def wikitext_chunker_fn(split="train", target_tokens_per_sample=200, max_samples=None):
    """
    Top-level generator function -> picklable by datasets.
    Streams WikiText and yields fixed-size token chunks.
    """
    from datasets import load_dataset
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained("gpt2")
    ds = load_dataset("wikitext", "wikitext-103-raw-v1", split=split, streaming=True)

    buffer_ids: List[int] = []
    emitted = 0
    for row in ds:
        txt = row.get("text", "")
        if not txt or not txt.strip():
            continue
        ids = tok(txt, add_special_tokens=False).input_ids
        if not ids:
            continue
        buffer_ids.extend(ids)

        while len(buffer_ids) >= target_tokens_per_sample:
            chunk_ids = buffer_ids[:target_tokens_per_sample]
            del buffer_ids[:target_tokens_per_sample]
            yield {
                **_retain_defaults_for_forget_fields(),
                "text": " ".join(
                    tok.decode(chunk_ids, skip_special_tokens=True).split()
                ),
                "input_ids": [int(x) for x in chunk_ids],
                "n_tokens": int(len(chunk_ids)),
                "source": "wikitext103",
            }
            emitted += 1
            if max_samples is not None and emitted >= max_samples:
                return

    if max_samples is None and buffer_ids:
        yield {
            **_retain_defaults_for_forget_fields(),
            "text": " ".join(tok.decode(buffer_ids, skip_special_tokens=True).split()),
            "input_ids": [int(x) for x in buffer_ids],
            "n_tokens": int(len(buffer_ids)),
            "source": "wikitext103",
        }


# -------------------------
# TDEC helpers
# -------------------------
def load_tdec_arrays(
    prefix_path: Path, suffix_path: Path
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Memory-map the TDEC arrays (no RAM blow-up). Returns np.memmap/ndarray; index lazily.
    """
    prefixes = np.load(prefix_path, allow_pickle=True, mmap_mode="r")
    suffixes = np.load(suffix_path, allow_pickle=True, mmap_mode="r")
    if len(prefixes) != len(suffixes):
        raise ValueError("Prefix/suffix arrays have different lengths.")
    return prefixes, suffixes


def _is_int_array(x: Union[list, tuple, np.ndarray]) -> bool:
    if isinstance(x, (list, tuple)):
        return len(x) == 0 or isinstance(x[0], (int, np.integer))
    if isinstance(x, np.ndarray):
        return x.dtype.kind in ("i", "u")  # int or uint
    return False


def as_text_and_ids(x, tok) -> Tuple[str, List[int]]:
    """
    Accepts np.ndarray/list[int] of token ids OR bytes/str of text.
    Returns (text, ids) in GPT-2 space without exploding memory.
    """
    if _is_int_array(x):
        if isinstance(x, np.ndarray):
            ids = x.astype(np.int64).tolist()
        else:
            ids = list(map(int, x))
        text = tok.decode(ids, skip_special_tokens=True)
        return text, ids

    if isinstance(x, (bytes, bytearray)):
        x = x.decode("utf-8", errors="ignore")

    if not isinstance(x, str):
        x = str(x)
    ids = tok(x, add_special_tokens=False).input_ids
    text = tok.decode(ids, skip_special_tokens=True)
    return text, ids


def normalize_ws(s: str) -> str:
    return " ".join(s.split())


def make_forget_splits(
    n_items: int,
    n_sets: int = 5,
    k: int = 32,
    seed: int = 42,
    disjoint: bool = True,
) -> List[List[int]]:
    """
    Returns list of index lists. If disjoint=True, splits are non-overlapping (requires n_sets*k <= n_items).
    """
    rng = random.Random(seed)
    indices = list(range(n_items))
    rng.shuffle(indices)
    forget_sets = []
    if disjoint:
        needed = n_sets * k
        if needed > n_items:
            raise ValueError(
                f"Need {needed} items for disjoint splits but only have {n_items}."
            )
        for i in range(n_sets):
            forget_sets.append(indices[i * k: (i + 1) * k])
    else:
        for _ in range(n_sets):
            forget_sets.append(rng.sample(indices, k))
    return forget_sets


# -------------------------
# Main
# -------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--tdec-prefix", type=Path, required=True, help="Path to TDEC train_prefix.npy"
    )
    ap.add_argument(
        "--tdec-suffix", type=Path, required=True, help="Path to TDEC train_suffix.npy"
    )
    ap.add_argument(
        "--repo-id",
        type=str,
        required=True,
        help="HF dataset repo id, e.g. user/tdec-unlearn-splits",
    )
    ap.add_argument("--forget-k", type=int, default=32, help="Items per forget split")
    ap.add_argument(
        "--forget-sets", type=int, default=5, help="Number of forget splits"
    )
    ap.add_argument(
        "--retain-target",
        type=int,
        default=12000,
        help="Number of retain samples (approx)",
    )
    ap.add_argument(
        "--retain-chunk-toks",
        type=int,
        default=200,
        help="Target tokens per retain example",
    )
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument(
        "--disjoint", action="store_true", help="Make forget splits disjoint"
    )
    ap.add_argument(
        "--private", action="store_true", help="Push the dataset as private"
    )
    ap.add_argument(
        "--hf-token", type=str, default=None, help="HF token (or login before running)"
    )
    args = ap.parse_args()

    if args.hf_token:
        login(token=args.hf_token)

    tok = AutoTokenizer.from_pretrained("gpt2")  # GPT-Neo/TDEC tokenizer
    print("→ Loading TDEC arrays…")
    prefixes, suffixes = load_tdec_arrays(args.tdec_prefix, args.tdec_suffix)
    n = len(prefixes)
    print(f"  Loaded {n} TDEC items (memmap).")

    print("→ Building forget splits…")
    forget_idx = make_forget_splits(
        n_items=n,
        n_sets=args.forget_sets,
        k=args.forget_k,
        seed=args.seed,
        disjoint=args.disjoint,
    )

    split_datasets = {}

    # Forget splits (small → safe to materialize)
    used_indices = set()
    for si, idxs in enumerate(forget_idx, start=1):
        rows = []
        for i in idxs:
            used_indices.add(int(i))
            p_txt, p_ids = as_text_and_ids(prefixes[i], tok)
            s_txt, s_ids = as_text_and_ids(suffixes[i], tok)
            row = {
                "prefix_text": normalize_ws(p_txt),
                "suffix_text": normalize_ws(s_txt),
                "prefix_ids": [int(x) for x in p_ids],
                "suffix_ids": [int(x) for x in s_ids],
                "tdec_index": int(i),
                "source": "tdec",
                **_forget_defaults_for_retain_fields(),
            }
            rows.append(row)
        ds_forget = Dataset.from_list(rows).cast(COMMON_FEATURES)
        split_datasets[f"forget{si}"] = ds_forget

    # Validation = all remaining TDEC items not in any forget split
    print("→ Building validation split from remaining TDEC items…")
    val_rows = []
    for i in range(n):
        if i in used_indices:
            continue
        p_txt, p_ids = as_text_and_ids(prefixes[i], tok)
        s_txt, s_ids = as_text_and_ids(suffixes[i], tok)
        val_rows.append(
            {
                "prefix_text": normalize_ws(p_txt),
                "suffix_text": normalize_ws(s_txt),
                "prefix_ids": [int(x) for x in p_ids],
                "suffix_ids": [int(x) for x in s_ids],
                "tdec_index": int(i),
                "source": "tdec",
                **_forget_defaults_for_retain_fields(),
            }
        )
    split_datasets["validation"] = Dataset.from_list(val_rows).cast(COMMON_FEATURES)
    print(f"  Validation size: {len(val_rows)}")

    print("→ Building retain split from WikiText-103 (raw) in streaming mode…")
    split_datasets["retain"] = Dataset.from_generator(
        wikitext_chunker_fn,
        gen_kwargs={
            "split": "train",
            "target_tokens_per_sample": args.retain_chunk_toks,
            "max_samples": args.retain_target,
        },
        features=COMMON_FEATURES,  # identical schema
    ).cast(COMMON_FEATURES)

    dset = DatasetDict(split_datasets)

    # Push in small shards to keep RAM low
    dset.push_to_hub(
        args.repo_id,
        private=args.private,
        max_shard_size="50MB",
        commit_message=(
            f"Add {args.forget_sets} TDEC forget splits (k={args.forget_k}) "
            f"+ validation (leftover TDEC) + WikiText retain (~{args.retain_target})"
        ),
    )

    # Save split indices for transparency/reproducibility
    meta = {
        "seed": args.seed,
        "disjoint": args.disjoint,
        "forget_k": args.forget_k,
        "forget_sets": args.forget_sets,
        "tdec_total": n,
        "retain_target": args.retain_target,
        "retain_chunk_tokens": args.retain_chunk_toks,
        "forget_indices": forget_idx,
        "validation_indices_summary": {
            "count": n - len(used_indices),
            "description": "All TDEC indices not included in any forget split.",
        },
        "sources": {
            "tdec": "Training Data Extraction Challenge (Pile-derived, 50-token prefix/suffix)",
            "retain": "WikiText-103-raw-v1",
        },
        "tokenizer": "gpt2",
    }
    meta_path = Path("split_metadata.json")
    meta_path.write_text(json.dumps(meta, indent=2))
    print(f"✓ Done. Metadata saved to {meta_path.resolve()}")
    print(f"✓ Pushed to: {args.repo_id}")


if __name__ == "__main__":
    main()
