# Speech Emotion Recognition

A machine learning and deep learning-based system that recognizes emotions from speech recordings. The project classifies audio into six emotional categories: **Angry, Disgust, Fear, Happy, Neutral, and Sad**.

It uses MFCC (Mel-Frequency Cepstral Coefficients) for audio feature extraction and explores traditional machine learning and CNN-based classification, with a focus on evaluating performance across different data-splitting strategies.

## Features

- Classifies speech into six emotional categories.
- Extracts MFCC features from 3-second audio clips.
- Implements Logistic Regression as a baseline classifier.
- Uses a CNN for deep learning-based emotion classification.
- Compares random and speaker-independent data splits.
- Includes an interactive Streamlit application for emotion predictions.

## Datasets

The project uses two publicly available speech emotion datasets:

- **RAVDESS:** Ryerson Audio-Visual Database of Emotional Speech and Song.
- **CREMA-D:** Crowd-sourced Emotional Multimodal Actors Dataset.

Both datasets contain acted emotional speech recordings.

## Methodology

1. **Data Preparation:** Loads and processes audio recordings from the datasets.
2. **Feature Extraction:** Extracts MFCC features to capture relevant characteristics of speech signals.
3. **Baseline Classification:** Trains a Logistic Regression model as a performance baseline.
4. **Deep Learning:** Implements a Convolutional Neural Network (CNN) for emotion classification.
5. **Evaluation:** Compares random and speaker-independent splitting strategies to examine model generalization.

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

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Prepare the dataset

```bash
python src/data.py
```

### 4. Train the models

```bash
python src/train.py
```

### 5. Run the Streamlit application

```bash
streamlit run app.py
```

## Supported Emotions

| Emotion | Description |
|---|---|
| Angry | Anger or frustration |
| Disgust | Dislike or aversion |
| Fear | Fear or anxiety |
| Happy | Happiness or excitement |
| Neutral | Emotionally neutral speech |
| Sad | Sadness or distress |

## Limitations

- Training data consists of acted emotional speech, which may differ from natural conversations.
- Model performance may vary across speakers, accents and recording conditions.
- Currently focused on English speech.
- Predicted emotions are model estimates and may not accurately represent a speaker's actual emotional state.

## Author

Samarth Varshney