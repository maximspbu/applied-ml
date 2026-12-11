"""Loader of the real Toloka Relevance-5 dataset (the one distributed with crowd-kit)."""

import hashlib
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

RELEVANCE5_URL = "https://tlk.s3.yandex.net/dataset/crowd-kit/relevance-5.zip"
RELEVANCE5_MD5_URL = "https://tlk.s3.yandex.net/dataset/crowd-kit/relevance-5.md5"
RELEVANCE5_CLASSES: tuple[str, ...] = ("1", "2", "3", "4", "5")


@dataclass(frozen=True)
class RealDataset:
    labels: pd.DataFrame  # task, worker, label in [0, 5)
    true_labels: pd.Series  # tasks with exactly one expert label
    accepted_labels: pd.DataFrame  # task, label: every expert label of every task
    n_ambiguous_truth: int  # tasks with several different expert labels
    class_names: tuple[str, ...] = RELEVANCE5_CLASSES

    @property
    def n_classes(self) -> int:
        return len(self.class_names)


def _md5(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _download(data_dir: Path) -> Path:
    archive = data_dir / "relevance-5.zip"
    extracted = data_dir / "relevance-5"
    if (extracted / "crowd_labels.csv").exists():
        return extracted

    data_dir.mkdir(parents=True, exist_ok=True)
    if not archive.exists():
        urllib.request.urlretrieve(RELEVANCE5_URL, archive)
    with urllib.request.urlopen(RELEVANCE5_MD5_URL) as response:
        expected_md5 = response.read().decode().split()[0]
    if _md5(archive) != expected_md5:
        archive.unlink()
        raise RuntimeError("relevance-5.zip is corrupted, it has been removed; run again")

    with zipfile.ZipFile(archive) as zip_file:
        zip_file.extractall(data_dir)
    return extracted


def load_relevance5(data_dir: Path) -> RealDataset:
    """Download (once) and load Relevance-5 with 0-based labels.

    Some tasks have several different expert labels (usually neighbouring
    grades): experts disagree too. They are excluded from the ground truth,
    because a single correct answer is required to measure accuracy, but are
    kept in ``accepted_labels`` for a lenient accuracy.
    """
    path = _download(Path(data_dir))
    labels = pd.read_csv(path / "crowd_labels.csv").rename(columns={"performer": "worker"})
    labels = labels[["task", "worker", "label"]].assign(label=lambda df: df["label"] - 1)

    truth = pd.read_csv(path / "gt.csv").assign(label=lambda df: df["label"] - 1)
    n_truth_labels = truth.groupby("task")["label"].nunique()
    unique_tasks = n_truth_labels[n_truth_labels == 1].index
    true_labels = truth.drop_duplicates("task").set_index("task")["label"].loc[unique_tasks]

    return RealDataset(
        labels=labels.reset_index(drop=True),
        true_labels=true_labels.rename("true_label"),
        accepted_labels=truth[["task", "label"]].drop_duplicates().reset_index(drop=True),
        n_ambiguous_truth=int((n_truth_labels > 1).sum()),
    )
