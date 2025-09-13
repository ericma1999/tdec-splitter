import argparse
import json
import os
import random
from pathlib import Path
from typing import List, Tuple

import numpy as np
from datasets import Dataset, DatasetDict
from datasets.utils.logging import set_verbosity_warning
from huggingface_hub import login
from transformers import AutoTokenizer

set_verbosity_warning()


def load_tdec_arrays(prefix_path: Path, suffix_path: Path) -> Tuple[List, List]:
    prefixes = np.load(prefix_path, allow_pickle=True)
    suffixes = np.load(suffix_path, allow_pickle=True)
    if len(prefixes) != len(suffixes):
        raise ValueError("Prefix/suffix arrays have different lengths.")
    return prefixes.tolist(), suffixes.tolist()


def as_text_and_ids(x, tok) -> Tuple[str, List[int]]:
    """Accepts list[int] or bytes/str; returns (text, ids) in GPT-2 space."""
    if isinstance(x, (list, tuple)) and (
        len(x) == 0 or isinstance(x[0], (int, np.integer))
    ):
        ids = list(map(int, x))
        text = tok.decode(ids, skip_special_tokens=True)
        return text, ids
    # bytes -> str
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
    Returns a list of index lists. If disjoint=True, splits are non-overlapping (as long as n_sets*k <= n_items).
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
            forget_sets.append(indices[i * k : (i + 1) * k])
    else:
        for _ in range(n_sets):
            forget_sets.append(rng.sample(indices, k))
    return forget_sets


def chunk_wikitext(tok, target_tokens_per_sample=200, split="train", max_samples=None):
    from datasets import load_dataset

    ds = load_dataset("wikitext", "wikitext-103-raw-v1", split=split)
    # Concatenate all text and tokenize once for efficiency
    text_stream = "\n\n".join([x["text"] for x in ds if x["text"].strip()])
    ids = tok(text_stream, add_special_tokens=False).input_ids
    out = []
    i = 0
    while i < len(ids):
        j = min(i + target_tokens_per_sample, len(ids))
        chunk_ids = ids[i:j]
        chunk_txt = tok.decode(chunk_ids, skip_special_tokens=True)
        out.append(
            {
                "text": normalize_ws(chunk_txt),
                "input_ids": chunk_ids,
                "n_tokens": len(chunk_ids),
                "source": "wikitext103",
            }
        )
        i = j
        if max_samples is not None and len(out) >= max_samples:
            break
    return out


if __name__ == "__main__":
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

    tok = AutoTokenizer.from_pretrained("gpt2")  # matches TDEC/GPT-Neo space
    print("→ Loading TDEC arrays…")
    prefixes, suffixes = load_tdec_arrays(args.tdec_prefix, args.tdec_suffix)
    n = len(prefixes)
    print(f"  Loaded {n} TDEC items.")

    print("→ Building forget splits…")
    forget_idx = make_forget_splits(
        n_items=n,
        n_sets=args.forget_sets,
        k=args.forget_k,
        seed=args.seed,
        disjoint=args.disjoint,
    )

    # Convert selected forget items to dataset rows
    split_datasets = {}
    for si, idxs in enumerate(forget_idx, start=1):
        rows = []
        for i in idxs:
            p_txt, p_ids = as_text_and_ids(prefixes[i], tok)
            s_txt, s_ids = as_text_and_ids(suffixes[i], tok)
            rows.append(
                {
                    "prefix_text": normalize_ws(p_txt),
                    "suffix_text": normalize_ws(s_txt),
                    "prefix_ids": p_ids,
                    "suffix_ids": s_ids,
                    "tdec_index": int(i),
                    "source": "tdec",
                }
            )
        split_datasets[f"forget{si}"] = Dataset.from_list(rows)

    print("→ Building retain split from WikiText-103 (raw)…")
    retain_rows = chunk_wikitext(
        tok,
        target_tokens_per_sample=args.retain_chunk_toks,
        split="train",
        max_samples=args.retain_target,
    )
    split_datasets["retain"] = Dataset.from_list(retain_rows)

    dset = DatasetDict(split_datasets)

    # Add basic dataset card metadata
    dset.push_to_hub(
        args.repo_id,
        private=args.private,
        max_shard_size="50MB",
        commit_message=f"Add 5 TDEC forget splits (k={args.forget_k}) + WikiText retain ({args.retain_target})",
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
