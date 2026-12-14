"""Build the two sampling budgets together, then resample values with StruCo."""

import numpy as np
import torch
from torch import Tensor
from torch.nn.functional import normalize

from .layout import Files
from .views import load_scene

BASE_SIZE = 128
CANDIDATE_SIZE = 512
REFERENCE_K = 32768
TOP_M = 8
MIN_SP_POINTS = 3

Bank = dict[str, Tensor]


def _sample(eligible: Tensor, budget: int) -> Tensor:
    if len(eligible) <= budget:
        return eligible
    indices = np.linspace(0, len(eligible) - 1, budget).round().astype(np.int64)
    return eligible[torch.from_numpy(indices)]


def build_banks(inputs: list[Files], unit: str, channels: int) -> tuple[Bank, Bank]:
    """Scene codes are positions in the training list, shared across both budgets."""
    batches = {"base": [], "candidates": []}
    for code, files in enumerate(inputs):
        scene = load_scene(files, channels)
        minimum = MIN_SP_POINTS if unit == "superpoint" else 1
        eligible = (scene.counts >= minimum).nonzero().flatten()
        if not len(eligible):
            print(f"Skipping {files.scene}: no eligible {unit} rows", flush=True)
            continue
        for name, budget in (("base", BASE_SIZE), ("candidates", CANDIDATE_SIZE)):
            pick = _sample(eligible, budget)
            batches[name].append(
                {
                    "keys": scene.key_rows(pick),
                    "values": scene.values[pick],
                    "scene": torch.full((len(pick),), code, dtype=torch.long),
                }
            )
        del scene
        if (code + 1) % 25 == 0:
            print(f"Sampled {code + 1}/{len(inputs)} training scenes", flush=True)

    if len(batches["base"]) < 2:
        raise ValueError("StruCo requires at least two training scenes with eligible features")

    def pack(name):
        parts = batches.pop(name)
        return {k: torch.cat([part[k] for part in parts]) for k in parts[0]}

    return pack("base"), pack("candidates")


def _norm(x: Tensor) -> Tensor:
    return normalize(x, dim=1, eps=1e-6)


def _concordance(x: Tensor, y: Tensor) -> Tensor:
    # A tiny training set may have fewer than K_R cross-scene neighbors.
    keep = x.isfinite()
    count = keep.sum(dim=1, keepdim=True)
    x = x.masked_fill(~keep, 0)
    y = y.masked_fill(~keep, 0)
    x = (x - x.sum(1, keepdim=True) / count.clamp_min(1)) * keep
    y = (y - y.sum(1, keepdim=True) / count.clamp_min(1)) * keep
    rho = (x * y).sum(1) / (x.norm(dim=1) * y.norm(dim=1) + 1e-6)
    return ((1 + rho.clamp(-1, 1)) * 0.5).masked_fill(count.flatten() < 2, 0)


@torch.no_grad()
def struco(query: Bank, reference: Bank, device: str, chunk: int) -> Tensor:
    """Pearson correlation using the same semantic neighbors in both spaces."""
    ref_v = _norm(reference["values"].to(device))
    ref_k = _norm(reference["keys"].to(device))
    ref_id = reference["scene"].to(device)
    k = min(REFERENCE_K, len(ref_v))
    scores = torch.empty(len(query["scene"]))
    for start in range(0, len(scores), chunk):
        sl = slice(start, start + chunk)
        semantic = _norm(query["values"][sl].to(device)) @ ref_v.T
        same = query["scene"][sl, None].to(device) == ref_id
        semantic.masked_fill_(same, -torch.inf)
        top, indices = semantic.topk(k, sorted=False)
        del semantic, same
        # Gathering scalar similarities avoids expanding [chunk, K_R, key_dim].
        structural = _norm(query["keys"][sl].to(device)) @ ref_k.T
        scores[sl] = _concordance(top, structural.gather(1, indices)).cpu()
        del structural, top, indices
        if (start // chunk + 1) % 100 == 0:
            print(f"StruCo {min(start + chunk, len(scores))}/{len(scores)}", flush=True)
    return scores


def _donors(
    base: Bank, candidates: Bank, low: Tensor, scores: Tensor, unit: str, device: str, chunk: int
):
    """Yield (base rows, chosen candidate rows) in CPU index space."""
    keys = _norm(candidates["keys"].to(device))
    scores = scores.to(device)

    def groups():
        if unit == "superpoint":
            yield low, slice(0, len(keys))
        else:
            # Banks are built in training-list order. Use contiguous scene slices.
            scene_ids = base["scene"][low]
            sizes = torch.bincount(candidates["scene"]).tolist()
            start = 0
            for code, size in enumerate(sizes):
                if size:
                    yield low[scene_ids == code], slice(start, start + size)
                start += size

    for rows, pool in groups():
        for batch in rows.split(chunk):
            if not len(batch):
                continue
            similarity = _norm(base["keys"][batch].to(device)) @ keys[pool].T
            sim, idx = similarity.topk(min(TOP_M, similarity.shape[1]))
            del similarity
            idx += pool.start
            joint = sim.clamp_min(0) * scores[idx]
            chosen = idx.gather(1, joint.topk(1).indices).flatten()
            yield batch, chosen.cpu()


def _apply_replacements(
    base: Bank, candidates: Bank, donors, base_scores: Tensor, candidate_scores: Tensor
) -> Bank:
    """Update rows where the selected donor improves StruCo; keep others unchanged."""
    values = base["values"].clone()
    origins = base["scene"].clone()
    for rows, chosen in donors:
        better = candidate_scores[chosen] > base_scores[rows]
        rows, chosen = rows[better], chosen[better]
        if not len(rows):
            continue
        values[rows] = _norm(candidates["values"][chosen])
        origins[rows] = candidates["scene"][chosen]
    # In superpoint mode a key and its replacement value may come from different scenes.
    return {**base, "values": values, "origin": origins}


@torch.no_grad()
def resample(base: Bank, candidates: Bank, unit: str, device: str, chunk: int) -> Bank:
    """Score entries against the base bank and resample lower-scoring values."""
    print("Scoring base entries", flush=True)
    base_scores = struco(base, base, device, chunk)
    print("Scoring candidates", flush=True)
    candidate_scores = struco(candidates, base, device, chunk)
    low = base_scores.argsort(stable=True)[: len(base_scores) // 2]
    donors = _donors(base, candidates, low, candidate_scores, unit, device, chunk)
    return _apply_replacements(base, candidates, donors, base_scores, candidate_scores)
