import copy

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    f1_score,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from data import EMOTIONS, IMAGES, MODELS, list_files, random_split, speaker_split
from features import extract_mfcc
from model import EmotionCNN

EPOCHS = 20
PATIENCE = 5
BATCH_SIZE = 64


def load_features(paths):
    cache = MODELS / "features.npz"
    names = np.array([path.name for path in paths])
    if cache.exists():
        saved = np.load(cache)
        if np.array_equal(saved["names"], names):
            print("Loaded saved MFCCs")
            return saved["X"]

    features = []
    for number, path in enumerate(paths, 1):
        features.append(extract_mfcc(path))
        if number % 500 == 0 or number == len(paths):
            print(f"MFCCs: {number}/{len(paths)}", flush=True)

    X = np.stack(features)
    MODELS.mkdir(exist_ok=True)
    np.savez(cache, X=X, names=names)
    return X


def baseline(X, y, train, test):
    summary = np.concatenate([X.mean(axis=2), X.std(axis=2)], axis=1)
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
    model.fit(summary[train], y[train])
    return model.predict(summary[test])


def augment(batch):
    batch = torch.roll(batch, int(torch.randint(-10, 11, (1,))), dims=3)
    start = int(torch.randint(0, batch.shape[3] - 10, (1,)))
    batch[:, :, :, start : start + 10] = 0
    return batch


def predict(model, X):
    model.eval()
    with torch.no_grad():
        return torch.cat([model(part) for part in X.split(BATCH_SIZE)]).argmax(1)


def train_cnn(X, y, train, valid):
    torch.manual_seed(42)
    mean = X[train].mean(axis=(0, 2), keepdims=True)
    std = X[train].std(axis=(0, 2), keepdims=True) + 1e-6
    inputs = torch.from_numpy((X - mean) / std).unsqueeze(1)
    targets = torch.from_numpy(y).long()

    loader = DataLoader(
        TensorDataset(inputs[train], targets[train]),
        batch_size=BATCH_SIZE,
        shuffle=True,
    )
    model = EmotionCNN(len(EMOTIONS))
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    loss_function = nn.CrossEntropyLoss()

    best_score, best_state, waited = -1.0, None, 0
    for epoch in range(1, EPOCHS + 1):
        model.train()
        for batch, labels in loader:
            if len(labels) < 2:
                continue
            optimizer.zero_grad()
            loss = loss_function(model(augment(batch.clone())), labels)
            loss.backward()
            optimizer.step()

        score = f1_score(y[valid], predict(model, inputs[valid]), average="macro")
        print(f"Epoch {epoch}/{EPOCHS}: validation F1 {score:.3f}", flush=True)

        if score > best_score:
            best_score, waited = score, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            waited += 1
            if waited >= PATIENCE:
                break

    model.load_state_dict(best_state)
    return model, inputs, mean, std


def report(name, y_true, y_pred):
    accuracy = accuracy_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred, average="macro")
    print(f"{name}: accuracy {accuracy:.3f}, macro F1 {f1:.3f}")


def main():
    paths, y, speakers = list_files()
    X = load_features(paths)

    random_train, _, random_test = random_split(y)
    train, valid, test = speaker_split(speakers)

    print("\nTraining CNN...")
    model, inputs, mean, std = train_cnn(X, y, train, valid)

    results = [
        (
            "Baseline, random split",
            y[random_test],
            baseline(X, y, random_train, random_test),
        ),
        ("Baseline, speaker split", y[test], baseline(X, y, train, test)),
        ("CNN, speaker split", y[test], predict(model, inputs[test]).numpy()),
    ]

    print("\nTest speakers:", sorted(set(speakers[test].tolist())))
    print("\n=== Test results ===")
    for name, y_true, y_pred in results:
        report(name, y_true, y_pred)

    _, y_true, y_pred = results[-1]
    print("\nCNN on unseen speakers, per emotion")
    print(
        classification_report(
            y_true,
            y_pred,
            labels=range(len(EMOTIONS)),
            target_names=EMOTIONS,
            zero_division=0,
        )
    )

    IMAGES.mkdir(exist_ok=True)
    ConfusionMatrixDisplay.from_predictions(
        y_true,
        y_pred,
        labels=range(len(EMOTIONS)),
        display_labels=EMOTIONS,
        normalize="true",
        values_format=".2f",
        cmap="Blues",
    )
    plt.title("CNN on unseen speakers")
    plt.tight_layout()
    plt.savefig(IMAGES / "confusion_matrix.png", dpi=150)

    MODELS.mkdir(exist_ok=True)
    torch.save(
        {
            "state": model.state_dict(),
            "mean": torch.from_numpy(mean),
            "std": torch.from_numpy(std),
        },
        MODELS / "model.pt",
    )
    print("Saved models/model.pt and images/confusion_matrix.png")


if __name__ == "__main__":
    main()