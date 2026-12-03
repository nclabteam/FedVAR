"""Shared helpers for the FedVAR ServerApp and ClientApp."""

import json
import logging
import random
from collections import OrderedDict
from datetime import date
from functools import partial
from pathlib import Path
from typing import List, Optional

import numpy as np
import torch
import yaml
from torch.optim import AdamW

from fedvar import paths
from fedvar.model.data.datamodule import FedVARDataModule
from fedvar.model.models.module import FedVARModule
from fedvar.model.models.components.network import FedVARNet
from fedvar.model.models.components.loss import ComputeLoss

log = logging.getLogger(__name__)

STRATEGIES = ("fedavg", "fedavgm", "fedyogi", "fedmedian")
PROTOTYPE_MODES = ("global", "local")

# State-dict entries that clients train and the server aggregates: the prompt context
# t_ctx and the temporal module T (paper Sec. 4.2), plus the running statistics of the
# selector's batch norm (Eq. 3). Everything else is frozen CLIP or fixed class-name tokens,
# rebuilt identically on every node, so it is never sent.
EXCHANGED_PREFIXES = ("net.prompt_learner.ctx", "net.temporal_model.", "net.selector_model.bn_layer.")


# --------------------------------------------------------------------------- config


def get_config(dataset: str) -> dict:
    """Load the per-dataset YAML (fedvar/configs/) for ``dataset``."""
    with open(paths.dataset_config_path(dataset)) as f:
        return yaml.safe_load(f)


def validate_run_config(rc) -> None:
    """Reject option combinations the code does not support, with one clear message each."""
    if rc["strategy"] not in STRATEGIES:
        raise ValueError(f"strategy='{rc['strategy']}' is not supported; use one of {STRATEGIES}.")
    if rc["prototype"] not in PROTOTYPE_MODES:
        raise ValueError(f"prototype='{rc['prototype']}' is not supported; use one of {PROTOTYPE_MODES}.")
    paths.dataset_config_path(rc["dataset"])
    test_dataset = rc.get("test-dataset", "")
    if test_dataset:
        paths.dataset_config_path(test_dataset)
    if test_dataset and test_dataset != rc["dataset"] and not rc["shared-context"]:
        raise ValueError(
            "Cross-domain evaluation (test-dataset different from dataset) needs shared-context=true: "
            "class-specific prompt contexts cannot be transferred to another label set (paper Sec. 7.3)."
        )
    if rc["partition-scheme"] == "unseen_class" and not rc["shared-context"]:
        raise ValueError("partition-scheme='unseen_class' needs shared-context=true (paper Sec. 7.4).")


# --------------------------------------------------------------------------- reproducibility


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# --------------------------------------------------------------------------- model / data


def build_model(net_cfg: dict, label_cfg: dict, shared_context: bool, output_dir: str = ".") -> FedVARModule:
    """Build the FedVAR Lightning module.

    ``net_cfg`` gives the architecture, loss and optimiser settings; ``label_cfg`` gives the
    label set (class names, normal id). They are the same YAML except for cross-domain
    evaluation, where the network trained on the source dataset is evaluated on the target
    dataset's classes.
    """
    labels_file = str(paths.package_file(label_cfg["data"]["labels_file"]))
    normal_id = label_cfg["data"]["normal_id"]

    net = FedVARNet(
        **net_cfg["net"],
        shared_context=shared_context,
        labels_file=labels_file,
        normal_id=normal_id,
    )
    loss = ComputeLoss(normal_id=normal_id, **net_cfg["loss"])
    optimizer = partial(AdamW, weight_decay=net_cfg["optimizer"]["weight_decay"])
    solver = net_cfg["solver"]
    return FedVARModule(
        net=net,
        loss=loss,
        optimizer=optimizer,
        lr=solver["lr"],
        prompt_learner_ratio=solver["prompt_learner_ratio"],
        temporal_model_ratio=solver["temporal_model_ratio"],
        num_classes=label_cfg["data"]["num_classes"],
        output_dir=output_dir,
    )


def build_datamodule(
    cfg: dict,
    features_root: Path,
    train_dir: Optional[Path] = None,
    test_dir: Optional[Path] = None,
) -> FedVARDataModule:
    """Data module for a client (``train_dir`` = its client_<i> folder) or the server (``test_dir``)."""
    data = cfg["data"]
    return FedVARDataModule(
        frames_root=str(features_root),
        annotation_file_normal=str(train_dir / paths.NORMAL_LIST) if train_dir else None,
        annotation_file_anomaly=str(train_dir / paths.ABNORMAL_LIST) if train_dir else None,
        annotation_file_test=str(test_dir / paths.TEST_LIST) if test_dir else None,
        annotation_file_temporal_test=str(test_dir / paths.TEMPORAL_TEST_LIST) if test_dir else None,
        labels_file=str(paths.package_file(data["labels_file"])),
        num_classes=data["num_classes"],
        normal_id=data["normal_id"],
        num_segments=data["num_segments"],
        seg_length=data["seg_length"],
        batch_size=data["batch_size"],
        batch_size_test=data["batch_size_test"],
        num_workers=data["num_workers"],
        pin_memory=data["pin_memory"],
        stride=data["stride"],
        ncrops=data["ncrops"],
    )


def trainer_kwargs() -> dict:
    return dict(
        accelerator="gpu" if torch.cuda.is_available() else "cpu",
        devices=1,
        logger=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        enable_checkpointing=False,
    )


# --------------------------------------------------------------------------- weights


def exchanged_keys(model: FedVARModule) -> List[str]:
    return [k for k in model.state_dict() if k.startswith(EXCHANGED_PREFIXES)]


def get_weights(model: FedVARModule) -> List[np.ndarray]:
    state = model.state_dict()
    return [state[k].detach().cpu().numpy() for k in exchanged_keys(model)]


def set_weights(model: FedVARModule, parameters: List[np.ndarray], skip_shape_mismatch: bool = False) -> None:
    """Load the exchanged parameters into ``model``.

    With ``skip_shape_mismatch`` (cross-domain evaluation only), entries whose shape depends on
    the label set (the selector batch-norm statistics) are left at their initial values.
    """
    keys = exchanged_keys(model)
    if len(keys) != len(parameters):
        raise ValueError(f"Expected {len(keys)} parameter arrays, got {len(parameters)}.")
    state = model.state_dict()
    new_state, skipped = OrderedDict(), []
    for k, v in zip(keys, parameters):
        tensor = torch.as_tensor(np.asarray(v))
        if tensor.shape != state[k].shape:
            if not skip_shape_mismatch:
                raise ValueError(f"Shape mismatch for {k}: {tuple(tensor.shape)} vs {tuple(state[k].shape)}")
            skipped.append(k)
            continue
        new_state[k] = tensor.to(state[k].dtype)
    model.load_state_dict(new_state, strict=False)
    if skipped:
        log.info("Not transferred (label-set dependent): %s", ", ".join(skipped))


# --------------------------------------------------------------------------- results


def make_run_dir(run_config) -> Path:
    """out/<date>/<strategy>/<partition-scheme>/<dataset>[_to_<test-dataset>]/run_<n>/"""
    dataset = run_config["dataset"]
    test_dataset = run_config.get("test-dataset", "") or dataset
    name = dataset if test_dataset == dataset else f"{dataset}_to_{test_dataset}"
    base = (
        paths.output_root(run_config)
        / str(date.today())
        / run_config["strategy"]
        / run_config["partition-scheme"]
        / name
    )
    base.mkdir(parents=True, exist_ok=True)
    n = 0
    while True:
        run_dir = base / f"run_{n}"
        try:
            run_dir.mkdir()
            return run_dir
        except FileExistsError:
            n += 1


def save_run_config(run_dir: Path, run_config, extra: dict) -> None:
    with open(run_dir / "config.json", "w") as f:
        json.dump({"run_config": dict(run_config), **extra}, f, indent=4, default=str)
