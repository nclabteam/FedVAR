"""Normality prototypes (paper Sec. 4.2, "Cross-Modal Alignment via Global Prototype").

Before the first federated round, every client i computes its local prototype
m_i = mean of the frozen-CLIP features of its normal training frames N_i (Eq. 6) and
shares (m_i, |N_i|). The server aggregates them into the global prototype (Eq. 7)

    m_g = sum_i |N_i| m_i / sum_i |N_i|,

broadcasts it once, and keeps it fixed for all rounds. Only the training lists
``Anomaly_Train_Normal.txt`` of the clients are read; test data is never used.

In this simulation the server runs the client-side step for every client
(``local_prototype_stats``) in ``server_fn`` before the strategy is built, then
writes the prototypes to the run folder, where clients and the server load them.
"""

import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch

from fedvar.paths import NORMAL_LIST, read_video_list

GLOBAL_PROTOTYPE_FILE = "ncentroid.pt"
LOCAL_PROTOTYPE_DIR = "local_prototypes"


def local_prototype_stats(normal_list: Path, features_root: Path) -> Tuple[np.ndarray, int]:
    """Client side (Eq. 6): sum and count of the CLIP features of every frame of the client's normal videos.

    m_i = sum / count. Sums are accumulated in float64.
    """
    total = None
    count = 0
    for video in read_video_list(normal_list):
        feats = np.load(features_root / f"{video}.npy")
        feats = feats.reshape(-1, feats.shape[-1]).astype(np.float64)
        total = feats.sum(axis=0) if total is None else total + feats.sum(axis=0)
        count += feats.shape[0]
    if count == 0:
        raise ValueError(f"No normal training frames listed in {normal_list}")
    return total, count


def aggregate_global_prototype(stats: List[Tuple[np.ndarray, int]]) -> torch.Tensor:
    """Server side (Eq. 7): m_g = sum_i |N_i| m_i / sum_i |N_i| = sum_i S_i / sum_i |N_i|, with S_i the feature sum of client i."""
    total = sum(s for s, _ in stats)
    count = sum(n for _, n in stats)
    return torch.from_numpy(total / count).float()


def compute_prototypes(client_dirs: List[Path], features_root: Path, run_dir: Path) -> Dict[str, object]:
    """Compute every m_i and m_g once and save them in ``run_dir``.

    Writes ``ncentroid.pt`` (m_g), ``local_prototypes/client_<i>.pt`` (m_i) and
    ``prototype_stats.json`` (|N_i| per client).
    """
    run_dir = Path(run_dir)
    (run_dir / LOCAL_PROTOTYPE_DIR).mkdir(parents=True, exist_ok=True)

    stats, counts = [], {}
    for cdir in client_dirs:
        total, count = local_prototype_stats(cdir / NORMAL_LIST, features_root)
        stats.append((total, count))
        counts[cdir.name] = count
        torch.save(torch.from_numpy(total / count).float(), run_dir / LOCAL_PROTOTYPE_DIR / f"{cdir.name}.pt")

    m_g = aggregate_global_prototype(stats)
    torch.save(m_g, run_dir / GLOBAL_PROTOTYPE_FILE)
    summary = {"normal_frames_per_client": counts, "total_normal_frames": sum(counts.values())}
    with open(run_dir / "prototype_stats.json", "w") as f:
        json.dump(summary, f, indent=4)
    return summary


def load_prototype(run_dir: Path, mode: str = "global", client_id: int = None) -> torch.Tensor:
    """Load m_g (mode "global") or client ``client_id``'s own m_i (mode "local", ablation in Table 9)."""
    if mode == "global" or client_id is None:
        path = Path(run_dir) / GLOBAL_PROTOTYPE_FILE
    elif mode == "local":
        path = Path(run_dir) / LOCAL_PROTOTYPE_DIR / f"client_{client_id}.pt"
    else:
        raise ValueError(f"Unknown prototype mode '{mode}' (use 'global' or 'local').")
    if not path.is_file():
        raise FileNotFoundError(f"Normality prototype not found: {path}. It is written by the server before round 1.")
    return torch.load(path, map_location="cpu", weights_only=True)
