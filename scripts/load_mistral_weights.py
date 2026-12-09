"""
Extract selected attention projections from Mistral-7B shards into float32 .npy files.
Each needed shard is downloaded once, tensors are extracted, the shard is deleted.
Weights keep the HF layout (out_features, in_features): y = x @ W.T.
Example:
    python -m scripts.load_mistral_weights --layers 0 16 31 --projections q k v o
"""
from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from safetensors import safe_open

from scripts.common import ROOT

INDEX_NAME = "model.safetensors.index.json"


def tensor_name(layer: int, proj: str) -> str:
    return f"model.layers.{layer}.self_attn.{proj}_proj.weight"


def cache_path(out_dir: Path, layer: int, proj: str) -> Path:
    return out_dir / f"mistral_L{layer}_{proj}_proj.npy"


def load_weight_map(repo: str, tmp_dir: Path) -> dict[str, str]:
    path = hf_hub_download(repo, INDEX_NAME, local_dir=tmp_dir)
    return json.loads(Path(path).read_text())["weight_map"]


def group_by_shard(weight_map: dict[str, str], wanted: list[tuple[int, str]]) -> dict[str, list[tuple[int, str]]]:
    """Shard filename -> list of (layer, proj). Raise early if a name is missing in weight_map."""
    result = {}

    for layer, proj in wanted:
        tensor = tensor_name(layer, proj)
        shard = weight_map.get(tensor)

        if shard is None:
            raise ValueError(f"{tensor} not in weight_map.")

        if shard not in result:
            result[shard] = [(layer, proj)]
        else:
            result[shard].append((layer, proj))

    return result


def extract_shard(repo: str, shard: str, items: list[tuple[int, str]], out_dir: Path, tmp_dir: Path) -> None:
    """Download shard, save each tensor as float32 C-ordered .npy, delete the shard."""
    shard_path = Path(hf_hub_download(repo, shard, local_dir=tmp_dir))

    try:
        with safe_open(shard_path, framework="pt", device="cpu") as f:
            for layer, proj in items:
                W = f.get_tensor(tensor_name(layer, proj))
                W_np = W.to(torch.float32).contiguous().numpy()
                np.save(cache_path(out_dir, layer, proj), W_np)
    finally:
        shard_path.unlink(missing_ok=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract attention projections from Mistral-7B into float32 .npy files.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--repo", default="mistralai/Mistral-7B-Instruct-v0.2")
    parser.add_argument("--layers", nargs="+", type=int, default=[0, 16, 31])
    parser.add_argument("--projections", nargs="+", choices=["q", "k", "v", "o"], default=["q", "k", "v", "o"])
    parser.add_argument("--out-dir", type=Path, default=ROOT / "weights" / "mistral")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    wanted = list(set([
        (layer, proj) for layer in args.layers for proj in args.projections
        if not cache_path(args.out_dir, layer, proj).exists()
    ]))
    if not wanted:
        print("All requested tensors already exist.")
        return

    with tempfile.TemporaryDirectory(dir=ROOT / "weights") as tmp:
        tmp_dir = Path(tmp)
        groups = group_by_shard(load_weight_map(args.repo, tmp_dir), wanted)
        for shard, items in groups.items():
            print(f"{shard}: {len(items)} tensors")
            extract_shard(args.repo, shard, items, args.out_dir, tmp_dir)
    print("done")


if __name__ == "__main__":
    main()