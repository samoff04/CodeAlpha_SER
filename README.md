# Speech Emotion Recognition

A machine learning and deep learning-based system that recognizes emotions from speech recordings. The project classifies audio into six emotional categories: **Angry, Disgust, Fear, Happy, Neutral, and Sad**.

It uses MFCC (Mel-Frequency Cepstral Coefficients) for audio feature extraction, Logistic Regression as a baseline classifier, and a Convolutional Neural Network (CNN) for emotion classification, with an emphasis on evaluating generalization across different speakers.

![Normalized Confusion Matrix](images/confusion_matrix.png)

## Features

- Classifies speech into six emotional categories.
- Extracts MFCC features from 3-second audio clips.
- Implements Logistic Regression as a baseline classifier.
- Uses a lightweight CNN for deep learning-based classification.
- Evaluates random and speaker-independent data splits.
- Includes an interactive Streamlit application for emotion predictions.
- Caches extracted audio features to speed up subsequent training runs.

## Datasets

The project uses two publicly available speech emotion datasets:

- **RAVDESS:** Ryerson Audio-Visual Database of Emotional Speech and Song.
- **CREMA-D:** Crowd-sourced Emotional Multimodal Actors Dataset.

Both datasets contain acted emotional speech recordings from multiple speakers.

## Methodology

1. **Data Preparation:** Loads audio recordings and extracts emotion labels and speaker information from filenames.
2. **Feature Extraction:** Processes audio at 16 kHz, trims silence, and extracts 40 MFCC features from 3-second clips.
3. **Baseline Classification:** Implements Logistic Regression for performance comparison.
4. **Deep Learning:** Trains a lightweight CNN to identify emotion-related patterns in speech features.
5. **Evaluation:** Compares random and speaker-independent evaluation strategies to examine model generalization.
6. **Visualization:** Generates a normalized confusion matrix to analyze classification performance.

## Tech Stack

- Python
- PyTorch
- Librosa
- SoundFile
- NumPy
- Pandas
- Scikit-learn
- Matplotlib
- Streamlit

## Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/samoff04/CodeAlpha_SER.git
cd CodeAlpha_SER
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

Activate it on Windows:

```powershell
venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Prepare the datasets

Place the extracted audio files inside their respective directories:

```text
data/
├── ravdess/
└── crema/
```

Verify dataset loading:

```bash
python src/data.py
```

### 5. Train the model

```bash
python src/train.py
```

### 6. Run the application

```bash
streamlit run app.py
```

Upload a WAV audio recording to view the predicted emotion and corresponding class probabilities.

## Supported Emotions

| Emotion | Description |
|---|---|
| Angry | Anger or frustration |
| Disgust | Dislike or aversion |
| Fear | Fear or anxiety |
| Happy | Happiness or excitement |
| Neutral | Emotionally neutral speech |
| Sad | Sadness or distress |

## Evaluation

The models are evaluated using:

- Accuracy
- Macro F1-score
- Per-class precision and recall
- Normalized confusion matrix

A speaker-independent split is used to evaluate generalization to unseen voices. Speakers in the test set are excluded from the training set, ensuring that the model is evaluated on voices it has not encountered during training.

## Limitations

- Training data consists of acted emotional speech, which may differ from natural conversations.
- Performance may vary across speakers, accents, and recording conditions.
- Currently focused on English speech.
- Predicted emotions represent model estimates and may not accurately reflect a speaker's actual emotional state.

## Author

Samarth Varshney