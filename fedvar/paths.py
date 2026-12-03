"""Path resolution and data checks. Every file path FedVAR reads is resolved here.

Relative paths are resolved against the repository root (the folder that holds
``pyproject.toml``), so runs do not depend on the current working directory.

    data root        run config "data-root", else $FEDVAR_DATA_ROOT, else ./data
    features         <data root>/<data.features_dir from the dataset YAML>/<video>.npy
    partitions       run config "partitions-root" (default ./partitions)
                     <partitions>/<dataset>/<scheme>/client_<i>/Anomaly_Train_{Normal,Abnormal}.txt
                     <partitions>/<dataset>/<scheme>/test/   (scheme-specific test split, if present)
                     <partitions>/<dataset>/test/            (otherwise: the dataset's test split)
    results          run config "output-dir" (default ./out)
"""

import os
import re
from pathlib import Path
from typing import Iterable, List, Optional

PACKAGE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = PACKAGE_DIR.parent

DATA_ROOT_ENV = "FEDVAR_DATA_ROOT"
DATA_HELP = "See the 'Data preparation' section of README.md."

DATASET_CONFIGS = {
    "UCFCrime": "ucfcrime.yaml",
    "XD-Violence": "xdviolence.yaml",
    "shanghaitech": "shanghaitech.yaml",
}

NORMAL_LIST = "Anomaly_Train_Normal.txt"
ABNORMAL_LIST = "Anomaly_Train_Abnormal.txt"
TEST_LIST = "Anomaly_Test.txt"
TEMPORAL_TEST_LIST = "Temporal_Anomaly_Annotation_for_Testing_Videos.txt"


class DataSetupError(FileNotFoundError):
    """A file or folder FedVAR needs is missing."""


def _resolve(path: str, base: Path = PROJECT_ROOT) -> Path:
    p = Path(os.path.expanduser(path))
    return p if p.is_absolute() else (base / p).resolve()


def dataset_config_path(dataset: str) -> Path:
    if dataset not in DATASET_CONFIGS:
        raise ValueError(f"Unknown dataset '{dataset}'. Choose one of: {', '.join(DATASET_CONFIGS)}.")
    return PACKAGE_DIR / "configs" / DATASET_CONFIGS[dataset]


def package_file(relative: str) -> Path:
    """A file shipped inside the fedvar package (e.g. a label CSV)."""
    return PACKAGE_DIR / relative


def data_root(run_config) -> Path:
    value = str(run_config.get("data-root", "") or "") or os.environ.get(DATA_ROOT_ENV, "") or "data"
    return _resolve(value)


def features_dir(run_config, dataset_cfg: dict) -> Path:
    return data_root(run_config) / dataset_cfg["data"]["features_dir"]


def partitions_root(run_config) -> Path:
    return _resolve(str(run_config.get("partitions-root", "") or "partitions"))


def output_root(run_config) -> Path:
    return _resolve(str(run_config.get("output-dir", "") or "out"))


def scheme_dir(run_config, dataset: str, scheme: str) -> Path:
    return partitions_root(run_config) / dataset / scheme


def client_dirs(run_config, dataset: str, scheme: str) -> List[Path]:
    """The client_<i> folders of a partition, ordered by i."""
    base = scheme_dir(run_config, dataset, scheme)
    if not base.is_dir():
        available = sorted(p.name for p in (partitions_root(run_config) / dataset).glob("*") if p.is_dir())
        raise DataSetupError(
            f"Partition folder not found: {base}\n"
            f"Available schemes for {dataset}: {', '.join(available) or 'none'}. {DATA_HELP}"
        )
    dirs = [p for p in base.iterdir() if p.is_dir() and re.fullmatch(r"client_\d+", p.name)]
    if not dirs:
        raise DataSetupError(f"No client_<i> folders in {base}. {DATA_HELP}")
    return sorted(dirs, key=lambda p: int(p.name.split("_")[1]))


def client_dir(run_config, dataset: str, scheme: str, client_id: int) -> Path:
    return scheme_dir(run_config, dataset, scheme) / f"client_{client_id}"


def test_dir(run_config, dataset: str, scheme: Optional[str]) -> Path:
    """Test split: the scheme's own test/ folder if it has one (unseen_class), else the dataset's."""
    if scheme:
        own = scheme_dir(run_config, dataset, scheme) / "test"
        if own.is_dir():
            return own
    return partitions_root(run_config) / dataset / "test"


def read_video_list(annotation_file: Path) -> List[str]:
    """Relative video paths (first column) of an annotation list."""
    with open(annotation_file) as f:
        return [line.split()[0] for line in f if line.strip()]


def require_files(paths: Iterable[Path]) -> None:
    missing = [p for p in paths if not Path(p).exists()]
    if missing:
        shown = "\n  ".join(str(p) for p in missing[:5])
        more = f"\n  ... and {len(missing) - 5} more" if len(missing) > 5 else ""
        raise DataSetupError(f"Missing {len(missing)} required file(s)/folder(s):\n  {shown}{more}\n{DATA_HELP}")


def check_features(feature_root: Path, video_lists: Iterable[Path], other_files: Iterable[Path] = ()) -> None:
    """Check that the features folder exists and holds a .npy file for every video in ``video_lists``."""
    if not feature_root.is_dir():
        raise DataSetupError(
            f"Features folder not found: {feature_root}\n"
            f"Set the data root with --run-config 'data-root=\"/path/to/data\"' or ${DATA_ROOT_ENV}. {DATA_HELP}"
        )
    files = [Path(f) for f in video_lists]
    require_files(files + [Path(f) for f in other_files])
    require_files(feature_root / f"{video}.npy" for f in files for video in read_video_list(f))
