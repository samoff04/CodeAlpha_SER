from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.model_selection import GroupShuffleSplit, train_test_split

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
MODELS = ROOT / "models"
IMAGES = ROOT / "images"

EMOTIONS = ["angry", "disgust", "fear", "happy", "neutral", "sad"]

RAVDESS_CODES = {
    "01": "neutral",
    "03": "happy",
    "04": "sad",
    "05": "angry",
    "06": "fear",
    "07": "disgust",
}

CREMA_CODES = {
    "ANG": "angry",
    "DIS": "disgust",
    "FEA": "fear",
    "HAP": "happy",
    "NEU": "neutral",
    "SAD": "sad",
}


def parse_name(path):
    parts = path.stem.split("-")
    if len(parts) == 7:
        if parts[0] != "03" or parts[1] != "01":
            return None
        emotion = RAVDESS_CODES.get(parts[2])
        speaker = "R" + parts[6]
    else:
        parts = path.stem.split("_")
        if len(parts) != 4:
            return None
        emotion = CREMA_CODES.get(parts[2])
        speaker = "C" + parts[0]
    if emotion is None:
        return None
    return EMOTIONS.index(emotion), speaker


def list_files():
    found = {}
    for path in sorted(DATA.rglob("*.wav")):
        info = parse_name(path)
        if info:
            found[path.name] = (path, *info)
    if not found:
        raise SystemExit(f"No audio files found in {DATA}")
    paths, labels, speakers = zip(*found.values())
    return list(paths), np.array(labels), np.array(speakers)


def speaker_split(speakers):
    index = np.arange(len(speakers))
    first = GroupShuffleSplit(n_splits=1, test_size=0.3, random_state=42)
    train, rest = next(first.split(index, groups=speakers))
    second = GroupShuffleSplit(n_splits=1, test_size=0.5, random_state=42)
    valid, test = next(second.split(rest, groups=speakers[rest]))
    return train, rest[valid], rest[test]


def random_split(labels):
    index = np.arange(len(labels))
    train, rest = train_test_split(
        index, test_size=0.3, stratify=labels, random_state=42
    )
    valid, test = train_test_split(
        rest, test_size=0.5, stratify=labels[rest], random_state=42
    )
    return train, valid, test


def main():
    paths, labels, speakers = list_files()
    print("Files:", len(paths))
    print("Speakers:", len(set(speakers)))
    counts = Counter(labels)
    for i, name in enumerate(EMOTIONS):
        print(f"{name}: {counts[i]}")


if __name__ == "__main__":
    main()