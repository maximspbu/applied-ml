"""Prepare the three vector datasets; labels are for cluster diagnostics only."""

import logging
from pathlib import Path
from urllib.request import urlretrieve

import numpy as np
import pandas as pd
import torch
from sklearn.decomposition import PCA

BANKING_SOURCE = (
    "https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/"
    "57ec275d8078af65b7731c2a98be812d844a6d6b/banking_data/"
)
MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"
MODEL_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
INTENTS = (
    "balance_not_updated_after_bank_transfer",
    "card_arrival",
    "cash_withdrawal_charge",
    "exchange_rate",
    "passcode_forgotten",
    "getting_virtual_card",
    "terminate_account",
    "wrong_amount_of_cash_received",
)


def bank_vectors(
    directory: Path, train_per_class: int, test_per_class: int, dimensions: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    directory.mkdir(parents=True, exist_ok=True)
    frames = []
    for split, count in (("train", train_per_class), ("test", test_per_class)):
        path = directory / f"{split}.csv"
        if not path.exists():
            urlretrieve(f"{BANKING_SOURCE}{split}.csv", path)
        frame = pd.read_csv(path).drop_duplicates("text")
        if frames:
            frame = frame[~frame["text"].isin(frames[0]["text"])]
        # Match official train/test splits and use only the selected intents.
        frames.append(
            pd.concat(
                [frame[frame["category"] == intent].sample(n=count, random_state=42) for intent in INTENTS],
                ignore_index=True,
            )
        )
    # Transformers imports a PyTorch helper that logs an unsupported stdout-redirect feature on Mac.
    # This experiment never uses distributed multiprocessing or that redirect.
    logging.getLogger("torch.distributed.elastic.multiprocessing.redirects").setLevel(logging.ERROR)
    from transformers import AutoModel, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REVISION)
    model = AutoModel.from_pretrained(MODEL_ID, revision=MODEL_REVISION).eval()
    text = pd.concat(frames, ignore_index=True)["text"].tolist()
    embeddings = []
    with torch.inference_mode():
        for start in range(0, len(text), 64):
            batch = tokenizer(
                text[start : start + 64], padding=True, truncation=True, max_length=128, return_tensors="pt"
            )
            mask = batch["attention_mask"].unsqueeze(-1)
            states = model(**batch).last_hidden_state
            pooled = (states * mask).sum(1) / mask.sum(1)
            embeddings.append(torch.nn.functional.normalize(pooled).numpy())
    vectors = np.concatenate(embeddings).astype(np.float64)
    boundary = len(frames[0])
    pca = PCA(n_components=dimensions, random_state=42, svd_solver="randomized")
    train = pca.fit_transform(vectors[:boundary])
    test = pca.transform(vectors[boundary:])
    return train, test, frames[1]["category"].to_numpy(), float(pca.explained_variance_ratio_.sum())


def artificial_vectors(
    seed: int, n_train: int, n_test: int, dimensions: int, clustered: bool
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    rng = np.random.default_rng(seed)
    n = n_train + n_test
    if not clustered:
        vectors = rng.standard_normal((n, dimensions))
        return vectors[:n_train], vectors[n_train:], None
    centers = rng.standard_normal((len(INTENTS), dimensions))
    labels = rng.integers(len(INTENTS), size=n)
    vectors = centers[labels] + rng.normal(0, 0.22, size=(n, dimensions))
    return vectors[:n_train], vectors[n_train:], labels[n_train:]
