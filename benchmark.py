"""DGA domain classification benchmark for Google Colab.

Batuhan Esen
Abdullah Eraslan
Visual Programming, 24 December 2026.
Two ML models: TF-IDF Logistic Regression and TF-IDF Linear SVM.
Two DL models: character CNN and stacked bidirectional LSTM.
The experiment treats domain names as text and never visits or resolves them.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import random
import re
import time
import urllib.request

import joblib
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np
import pandas as pd
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, average_precision_score, classification_report,
    confusion_matrix, f1_score, precision_recall_curve, precision_score,
    recall_score, roc_auc_score, roc_curve,
)
from sklearn.svm import LinearSVC
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence
from torch.utils.data import DataLoader, TensorDataset


# These settings define the reported experiment. Changing them changes the results.
SEED = 42
DATASET_ID = "snsec-net/dga-detection-drift26dsn"
DATASET_REVISION = '3b31077020cd1c013d0a75cad51042a2327c4521'  # The resolved revision is saved in dataset_manifest.json.
ROOT = Path("DGA_Benchmark")
TRAIN_PER_CLASS = 6000
VALIDATION_PER_CLASS = 1500
TEST_PER_CLASS = 2000
MAX_LENGTH = 64
EPOCHS = 12
BATCH_SIZE = 256
PATIENCE = 3
DEVICE = torch.device("cpu")
ALPHABET = "abcdefghijklmnopqrstuvwxyz0123456789-."
CHAR_TO_ID = {c: i + 2 for i, c in enumerate(ALPHABET)}
VOCAB_SIZE = len(CHAR_TO_ID) + 2  # PAD=0 and UNK=1.
COLORS = ["#2563eb", "#059669", "#d97706", "#9333ea"]
MODEL_NAMES = ["Logistic Regression", "Linear SVM", "Character CNN", "BiLSTM"]


def seed_everything(seed=SEED):
    """Make the CPU experiment repeatable within the same software environment."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)


def get_json(url):
    with urllib.request.urlopen(url, timeout=120) as response:
        return json.load(response)


def download(url, destination):
    """Cache an exact dataset file so a second run does not download it again."""
    destination = Path(destination)
    if not destination.exists():
        destination.parent.mkdir(parents=True, exist_ok=True)
        print("Downloading", destination.name, flush=True)
        temporary = destination.with_suffix(destination.suffix + ".part")
        urllib.request.urlretrieve(url, temporary)
        temporary.replace(destination)
    return destination


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def prepare_data():
    """Take balanced, disjoint samples with 2019 development and 2025 testing."""
    data_dir = ROOT / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    revision = DATASET_REVISION or get_json(
        f"https://huggingface.co/api/datasets/{DATASET_ID}"
    )["sha"]
    record = get_json("https://api.datacite.org/dois/10.21227/za2s-9e09")["data"]["attributes"]
    if int(record["publicationYear"]) != 2026:
        raise ValueError("The dataset publication year no longer matches the assignment.")
    manifest = {
        "dataset_id": DATASET_ID, "revision": revision,
        "doi": "10.21227/za2s-9e09", "publication_year": record["publicationYear"],
        "doi_created": record.get("created"), "ieee_url": record["url"],
        "license": "CC BY-NC-SA 3.0 (as stated by the dataset publisher)",
        "seed": SEED, "files": [], "splits": {},
    }
    seen = set()
    result = {}
    specifications = [
        ("train", 19, "train", TRAIN_PER_CLASS),
        ("validation", 19, "val", VALIDATION_PER_CLASS),
        ("test", 25, "val", TEST_PER_CLASS),
    ]
    for role, year, partition, count in specifications:
        parts = []
        for label, class_name in [(0, "benign"), (1, "dga")]:
            filename = f"T{year}_{class_name}_{partition}.parquet"
            url = f"https://huggingface.co/datasets/{DATASET_ID}/resolve/{revision}/DRIFT_input_eSLD/{filename}"
            source = download(url, data_dir / "source" / filename)
            frame = pd.read_parquet(source, columns=["domain", "label"])
            original_count = len(frame)
            frame = frame.dropna(subset=["domain", "label"]).copy()
            frame["domain"] = frame["domain"].astype(str).str.strip().str.lower()
            frame = frame[frame["domain"].str.fullmatch(r"[a-z0-9.-]+", na=False)]
            if not frame["label"].eq(label).all():
                raise ValueError(f"Unexpected class labels in {filename}")
            frame = frame.drop_duplicates("domain")
            overlap_count = int(frame["domain"].isin(seen).sum())
            frame = frame[~frame["domain"].isin(seen)]
            if len(frame) < count:
                raise ValueError(f"Too few eligible domains in {filename}")
            selected = frame.sample(n=count, random_state=SEED + year * 10 + label).copy()
            selected["year"] = 2000 + year
            seen.update(selected["domain"])
            parts.append(selected)
            manifest["files"].append({
                "role": role, "filename": filename, "url": url,
                "source_rows": original_count, "excluded_seen": overlap_count,
                "sample_rows": count, "sha256": sha256_file(source),
            })
        merged = pd.concat(parts, ignore_index=True).sample(frac=1, random_state=SEED).reset_index(drop=True)
        merged.to_csv(data_dir / f"{role}.csv", index=False)
        manifest["splits"][role] = {
            "rows": len(merged), "class_counts": merged["label"].value_counts().sort_index().to_dict(),
            "year": int(merged["year"].iloc[0]),
            "sha256": sha256_file(data_dir / f"{role}.csv"),
        }
        result[role] = merged
    for left, right in [("train", "validation"), ("train", "test"), ("validation", "test")]:
        assert set(result[left].domain).isdisjoint(result[right].domain)
    (ROOT / "dataset_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("DATASET REVISION:", revision, flush=True)
    print("SPLITS:", json.dumps(manifest["splits"], indent=2), flush=True)
    return result, manifest


def encode_domains(domains):
    encoded = np.zeros((len(domains), MAX_LENGTH), dtype=np.int64)
    lengths = np.zeros(len(domains), dtype=np.int64)
    for row, domain in enumerate(domains):
        tokens = [CHAR_TO_ID.get(character, 1) for character in str(domain)[:MAX_LENGTH]]
        encoded[row, :len(tokens)] = tokens
        lengths[row] = max(1, len(tokens))
    return torch.from_numpy(encoded), torch.from_numpy(lengths)


class CharacterCNN(nn.Module):
    """Two convolutional layers learn local character patterns."""
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(VOCAB_SIZE, 16, padding_idx=0)
        self.convolution = nn.Sequential(
            nn.Conv1d(16, 64, kernel_size=3, padding=1), nn.ReLU(),
            nn.Conv1d(64, 64, kernel_size=5, padding=2), nn.ReLU(),
        )
        self.classifier = nn.Sequential(nn.Linear(64, 32), nn.ReLU(), nn.Dropout(0.3), nn.Linear(32, 1))

    def forward(self, x, lengths):
        hidden = self.convolution(self.embedding(x).transpose(1, 2))
        mask = torch.arange(x.shape[1], device=x.device)[None, :] >= lengths[:, None]
        hidden = hidden.masked_fill(mask[:, None, :], float("-inf"))
        return self.classifier(hidden.amax(dim=2)).squeeze(1)


class CharacterBiLSTM(nn.Module):
    """Two bidirectional recurrent layers learn sequential character context."""
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(VOCAB_SIZE, 16, padding_idx=0)
        self.lstm = nn.LSTM(16, 32, num_layers=2, batch_first=True, bidirectional=True, dropout=0.2)
        self.classifier = nn.Sequential(nn.Linear(64, 32), nn.ReLU(), nn.Dropout(0.3), nn.Linear(32, 1))

    def forward(self, x, lengths):
        packed = pack_padded_sequence(self.embedding(x), lengths.cpu(), batch_first=True, enforce_sorted=False)
        _, (hidden, _) = self.lstm(packed)
        representation = torch.cat([hidden[-2], hidden[-1]], dim=1)
        return self.classifier(representation).squeeze(1)


def tensor_dataset(frame):
    x, lengths = encode_domains(frame.domain.tolist())
    return TensorDataset(x, lengths, torch.tensor(frame.label.to_numpy(), dtype=torch.float32))


@torch.no_grad()
def neural_predictions(model, loader):
    model.eval()
    probabilities, labels, losses = [], [], []
    loss_function = nn.BCEWithLogitsLoss(reduction="sum")
    for x, lengths, y in loader:
        logits = model(x.to(DEVICE), lengths.to(DEVICE))
        losses.append(float(loss_function(logits, y.to(DEVICE)).cpu()))
        probabilities.extend(torch.sigmoid(logits).cpu().numpy().tolist())
        labels.extend(y.numpy().tolist())
    return np.array(probabilities), sum(losses) / len(labels)


def fit_neural(name, model_type, train, validation):
    seed_everything()
    model = model_type().to(DEVICE)
    generator = torch.Generator().manual_seed(SEED)
    training_loader = DataLoader(tensor_dataset(train), batch_size=BATCH_SIZE, shuffle=True, generator=generator)
    validation_loader = DataLoader(tensor_dataset(validation), batch_size=BATCH_SIZE, shuffle=False)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=0.0001)
    loss_function = nn.BCEWithLogitsLoss()
    history, best_state, best_f1, best_epoch, waiting = [], None, -1.0, 0, 0
    started = time.perf_counter()
    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss = 0.0
        for x, lengths, labels in training_loader:
            optimizer.zero_grad(set_to_none=True)
            logits = model(x.to(DEVICE), lengths.to(DEVICE))
            loss = loss_function(logits, labels.to(DEVICE))
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += float(loss.detach()) * len(labels)
        scores, validation_loss = neural_predictions(model, validation_loader)
        validation_f1 = f1_score(validation.label, scores >= 0.5, zero_division=0)
        row = {"epoch": epoch, "train_loss": total_loss / len(train), "validation_loss": validation_loss,
               "validation_f1": float(validation_f1)}
        history.append(row)
        print(f"{name}: epoch {epoch:02d}, loss={row['train_loss']:.4f}, val_F1={validation_f1:.4f}", flush=True)
        if validation_f1 > best_f1 + 0.0001:
            best_f1, best_epoch, waiting = validation_f1, epoch, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            waiting += 1
        if waiting >= PATIENCE:
            break
    model.load_state_dict(best_state)
    duration = time.perf_counter() - started
    info = {"best_epoch": best_epoch, "epochs_run": len(history), "validation_f1": float(best_f1),
            "parameters": sum(p.numel() for p in model.parameters()), "fit_seconds": duration}
    pd.DataFrame(history).to_csv(ROOT / "results" / f"{name.lower().replace(' ', '_')}_history.csv", index=False)
    torch.save(model.state_dict(), ROOT / "models" / f"{name.lower().replace(' ', '_')}.pt")
    return model, history, info


def wilson_interval(correct, count):
    p, z = correct / count, 1.96
    denominator = 1 + z * z / count
    center = (p + z * z / (2 * count)) / denominator
    half = z * math.sqrt(p * (1 - p) / count + z * z / (4 * count * count)) / denominator
    return center - half, center + half


def evaluate(name, truth, scores, prediction, info):
    matrix = confusion_matrix(truth, prediction, labels=[0, 1])
    tn, fp, fn, tp = matrix.ravel()
    lower, upper = wilson_interval(int(tn + tp), len(truth))
    metrics = {
        "model": name, "accuracy": accuracy_score(truth, prediction),
        "precision": precision_score(truth, prediction, zero_division=0),
        "recall": recall_score(truth, prediction, zero_division=0),
        "f1": f1_score(truth, prediction, zero_division=0), "roc_auc": roc_auc_score(truth, scores),
        "average_precision": average_precision_score(truth, scores),
        "false_positive_rate": fp / (tn + fp), "false_negative_rate": fn / (fn + tp),
        "accuracy_ci_low": lower, "accuracy_ci_high": upper,
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp), **info,
    }
    report = classification_report(truth, prediction, target_names=["Benign", "DGA"], output_dict=True, zero_division=0)
    pd.DataFrame(report).transpose().to_csv(ROOT / "results" / f"{name.lower().replace(' ', '_')}_classification_report.csv")
    print("RESULT", json.dumps(metrics), flush=True)
    return metrics


def save_figure(figure, stem):
    figure.savefig(ROOT / "figures" / f"{stem}.png", dpi=180, bbox_inches="tight")
    figure.savefig(ROOT / "figures" / f"{stem}.pdf", bbox_inches="tight")
    plt.close(figure)


def make_figures(splits, metrics, predictions, histories):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11,
                         "axes.spines.top": False, "axes.spines.right": False})
    test = splits["test"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    counts = [[int((splits[s].label == c).sum()) for s in ["train", "validation", "test"]] for c in [0, 1]]
    for c, title in enumerate(["Benign", "DGA"]):
        axes[0].bar(np.arange(3) + (c - 0.5) * 0.36, counts[c], 0.36, label=title, color=COLORS[c])
    axes[0].set_xticks(range(3), ["Train 2019", "Validation 2019", "Test 2025"])
    axes[0].set_ylabel("Number of domains")
    axes[0].legend()
    axes[0].set_title("Disjoint balanced samples")
    for c, title in enumerate(["Benign", "DGA"]):
        axes[1].hist(test.loc[test.label == c, "domain"].str.len(), bins=range(1, 67, 3), alpha=0.65, label=title, color=COLORS[c])
    axes[1].set_xlabel("eSLD length in characters")
    axes[1].set_ylabel("Test domains")
    axes[1].legend()
    axes[1].set_title("Test string lengths")
    fig.tight_layout()
    save_figure(fig, "dataset_overview")

    fig, ax = plt.subplots(figsize=(10, 4.5))
    for i, metric in enumerate(["accuracy", "precision", "recall", "f1"]):
        values = metrics[metric].to_numpy() * 100
        bars = ax.bar(np.arange(4) + (i - 1.5) * 0.19, values, 0.19, label=metric.replace("f1", "F1").title(), color=COLORS[i])
        ax.bar_label(bars, fmt="%.1f", fontsize=8, padding=2)
    ax.set_xticks(range(4), MODEL_NAMES)
    ax.set_ylim(0, 108)
    ax.set_ylabel("Score (%)")
    ax.legend(ncol=4, loc="lower center", bbox_to_anchor=(0.5, 1.01), frameon=False)
    fig.tight_layout()
    save_figure(fig, "metric_comparison")

    fig, axes = plt.subplots(2, 2, figsize=(8.5, 7.2))
    for ax, (_, row) in zip(axes.flat, metrics.iterrows()):
        matrix = np.array([[row.tn, row.fp], [row.fn, row.tp]], dtype=int)
        ax.imshow(matrix, cmap="Blues", vmin=0, vmax=TEST_PER_CLASS)
        for r in range(2):
            for c in range(2):
                ax.text(c, r, str(matrix[r, c]), ha="center", va="center", fontsize=17,
                        color="white" if matrix[r, c] > TEST_PER_CLASS * 0.55 else "#111827")
        ax.set_xticks([0, 1], ["Benign", "DGA"])
        ax.set_yticks([0, 1], ["Benign", "DGA"])
        ax.set_xlabel("Predicted class")
        ax.set_ylabel("True class")
        ax.set_title(row.model)
    fig.tight_layout()
    save_figure(fig, "confusion_matrices")

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.8))
    for color, (_, row) in zip(COLORS, metrics.iterrows()):
        score = predictions[row.model]["scores"]
        fpr, tpr, _ = roc_curve(test.label, score)
        precision, recall, _ = precision_recall_curve(test.label, score)
        axes[0].plot(fpr, tpr, color=color, label=f"{row.model} ({row.roc_auc:.3f})")
        axes[1].plot(recall, precision, color=color, label=f"{row.model} ({row.average_precision:.3f})")
    axes[0].plot([0, 1], [0, 1], "--", color="#9ca3af", linewidth=1)
    axes[0].set(xlabel="False positive rate", ylabel="True positive rate", title="ROC curves (AUC in legend)", xlim=(0, 1), ylim=(0, 1.02))
    axes[1].axhline(0.5, color="#9ca3af", linestyle="--", linewidth=1)
    axes[1].set(xlabel="Recall", ylabel="Precision", title="Precision-recall curves (AP in legend)", xlim=(0, 1), ylim=(0, 1.02))
    for ax in axes:
        ax.legend(fontsize=8, loc="lower left")
    fig.tight_layout()
    save_figure(fig, "roc_pr_curves")

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4))
    for name, history in histories.items():
        frame = pd.DataFrame(history)
        color = COLORS[MODEL_NAMES.index(name)]
        axes[0].plot(frame.epoch, frame.train_loss, color=color, label=f"{name} training")
        axes[0].plot(frame.epoch, frame.validation_loss, color=color, linestyle="--", label=f"{name} validation")
        axes[1].plot(frame.epoch, frame.validation_f1, color=color, marker="o", label=name)
    axes[0].set(xlabel="Epoch", ylabel="Binary cross-entropy", title="Learning curves")
    axes[1].set(xlabel="Epoch", ylabel="DGA F1-score", title="Validation F1 and checkpoint selection")
    for ax in axes:
        ax.legend(fontsize=8)
    fig.tight_layout()
    save_figure(fig, "learning_curves")

    fig, ax = plt.subplots(figsize=(10, 3.8))
    ax.axis("off")
    boxes = {
        "source": (0.02, 0.38, 0.16, 0.25, "2026 dataset\n2019 / 2025 files"),
        "train": (0.25, 0.68, 0.20, 0.24, "2019 training\n12,000 domains"),
        "val": (0.25, 0.36, 0.20, 0.24, "2019 validation\n3,000 domains"),
        "test": (0.25, 0.04, 0.20, 0.24, "2025 held-out test\n4,000 unseen domains"),
        "ml": (0.53, 0.68, 0.19, 0.24, "TF-IDF\nLR and Linear SVM"),
        "dl": (0.53, 0.36, 0.19, 0.24, "Character encoding\nCNN and BiLSTM"),
        "out": (0.80, 0.36, 0.18, 0.24, "Shared evaluation\nMetrics and figures"),
    }
    for key, (x, y, w, h, label) in boxes.items():
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.008", facecolor="#eff6ff", edgecolor="#1e3a8a", linewidth=1.1))
        ax.text(x + w / 2, y + h / 2, label, ha="center", va="center", fontsize=8.5)
    for source, target in [("source", "train"), ("source", "val"), ("source", "test"), ("train", "ml"), ("train", "dl"), ("val", "ml"), ("val", "dl"), ("ml", "out"), ("dl", "out"), ("test", "out")]:
        sx, sy, sw, sh, _ = boxes[source]
        tx, ty, tw, th, _ = boxes[target]
        ax.add_patch(FancyArrowPatch((sx + sw + 0.009, sy + sh / 2), (tx - 0.013, ty + th / 2), arrowstyle="-|>", mutation_scale=10, color="#64748b", linewidth=0.9))
    ax.set(xlim=(0, 1), ylim=(0, 1))
    fig.tight_layout()
    save_figure(fig, "workflow")


def run_benchmark():
    seed_everything()
    for folder in ["results", "figures", "models"]:
        (ROOT / folder).mkdir(parents=True, exist_ok=True)
    splits, manifest = prepare_data()
    train, validation, test = [splits[name] for name in ["train", "validation", "test"]]
    vectorizer = TfidfVectorizer(analyzer="char", ngram_range=(2, 4), min_df=2, max_features=30000, sublinear_tf=True, dtype=np.float32)
    vector_started = time.perf_counter()
    x_train = vectorizer.fit_transform(train.domain)
    x_validation = vectorizer.transform(validation.domain)
    x_test = vectorizer.transform(test.domain)
    vector_seconds = time.perf_counter() - vector_started
    joblib.dump(vectorizer, ROOT / "models" / "tfidf.joblib")
    fitted, results, predictions, histories, tuning = {}, [], {}, {}, []
    for name, estimator_type in [("Logistic Regression", LogisticRegression), ("Linear SVM", LinearSVC)]:
        best_model, best_f1, best_c = None, -1.0, None
        started = time.perf_counter()
        for c in [0.1, 1.0, 10.0]:
            model = estimator_type(C=c, max_iter=2500, random_state=SEED)
            model.fit(x_train, train.label)
            value = f1_score(validation.label, model.predict(x_validation))
            tuning.append({"model": name, "C": c, "validation_f1": float(value)})
            if value > best_f1:
                best_model, best_f1, best_c = model, value, c
        duration = time.perf_counter() - started
        prediction_started = time.perf_counter()
        scores = best_model.decision_function(x_test)
        predicted = best_model.predict(x_test)
        inference_seconds = time.perf_counter() - prediction_started
        info = {"C": best_c, "validation_f1": float(best_f1), "fit_seconds": duration,
                "inference_seconds": inference_seconds, "parameters": int(best_model.coef_.size + best_model.intercept_.size)}
        results.append(evaluate(name, test.label, scores, predicted, info))
        predictions[name] = {"scores": scores, "predicted": predicted}
        fitted[name] = best_model
        joblib.dump(best_model, ROOT / "models" / f"{name.lower().replace(' ', '_')}.joblib")
    pd.DataFrame(tuning).to_csv(ROOT / "results" / "validation_search.csv", index=False)
    test_loader = DataLoader(tensor_dataset(test), batch_size=BATCH_SIZE, shuffle=False)
    for name, model_type in [("Character CNN", CharacterCNN), ("BiLSTM", CharacterBiLSTM)]:
        model, history, info = fit_neural(name, model_type, train, validation)
        started = time.perf_counter()
        scores, _ = neural_predictions(model, test_loader)
        info["inference_seconds"] = time.perf_counter() - started
        predicted = (scores >= 0.5).astype(int)
        results.append(evaluate(name, test.label, scores, predicted, info))
        predictions[name] = {"scores": scores, "predicted": predicted}
        fitted[name], histories[name] = model, history
    metrics = pd.DataFrame(results)
    metrics.to_csv(ROOT / "results" / "metrics.csv", index=False)
    for name in MODEL_NAMES:
        output = test.copy()
        output["score"] = predictions[name]["scores"]
        output["prediction"] = predictions[name]["predicted"]
        output.to_csv(ROOT / "results" / f"{name.lower().replace(' ', '_')}_predictions.csv", index=False)
    metadata = {
        "author": "Batuhan Esen",
        "co_author": "Abdullah Eraslan",
        "course": "Visual Programming",
        "execution_platform": "Google Colab" if "COLAB_RELEASE_TAG" in os.environ else platform.platform(),
        "python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
        "scikit_learn": sklearn.__version__, "pytorch": torch.__version__, "device": str(DEVICE),
        "torch_threads": torch.get_num_threads(), "seed": SEED, "max_length": MAX_LENGTH,
        "epochs": EPOCHS, "batch_size": BATCH_SIZE, "patience": PATIENCE,
        "tfidf_features": len(vectorizer.vocabulary_), "tfidf_seconds": vector_seconds,
        "truncated_domains": {name: int(frame.domain.str.len().gt(MAX_LENGTH).sum()) for name, frame in splits.items()},
        "metrics": results,
    }
    (ROOT / "results" / "experiment.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    make_figures(splits, metrics, predictions, histories)
    print("\nFINAL TEST METRICS\n", metrics[["model", "accuracy", "precision", "recall", "f1", "roc_auc"]].to_string(index=False), flush=True)
    print("All measured outputs are in", ROOT.resolve(), flush=True)
    return {"models": fitted, "vectorizer": vectorizer, "splits": splits,
            "metrics": metrics, "predictions": predictions, "manifest": manifest}


def predict_domain(domain, benchmark):
    """Score a supplied eSLD string without making any DNS or HTTP requests."""
    domain = domain.strip().lower()
    if not re.fullmatch(r"[a-z0-9.-]{1,253}", domain):
        raise ValueError("Enter an eSLD text string with letters, digits, hyphens or dots.")
    feature = benchmark["vectorizer"].transform([domain])
    x, lengths = encode_domains([domain])
    rows = []
    for name in MODEL_NAMES:
        model = benchmark["models"][name]
        if name in MODEL_NAMES[:2]:
            score = float(model.decision_function(feature)[0])
            prediction = int(model.predict(feature)[0])
            score_type = "decision margin"
        else:
            model.eval()
            with torch.no_grad():
                score = float(torch.sigmoid(model(x.to(DEVICE), lengths.to(DEVICE))).cpu()[0])
            prediction, score_type = int(score >= 0.5), "sigmoid score"
        rows.append({"Model": name, "Prediction": "DGA" if prediction else "Benign", "Score": round(score, 4), "Score type": score_type})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    BENCHMARK = run_benchmark()
