# Speech Emotion Recognition

Recognises six emotions from speech (**angry, disgust, fear, happy, neutral,
sad**) and tests the model on speakers it has not heard during training.

## Highlights
- 40 MFCC features from 3-second clips
- Lightweight CNN built in PyTorch, with a Logistic Regression baseline
- Speaker-independent train, validation and test sets
- Streamlit app to try your own WAV files

## Datasets
| Dataset | Speakers | Licence |
|---|---|---|
| [RAVDESS](https://zenodo.org/records/1188976) | 24 | CC BY-NC-SA 4.0 |
| [CREMA-D](https://github.com/CheyneyComputerScience/CREMA-D) | 91 | Open Database License |

Both contain acted emotional speech in English.

## Method
1. Read emotion and speaker labels from file names
2. Resample to 16 kHz, trim silence and extract MFCCs
3. Split by speaker, so no voice appears in more than one set
4. Augment training clips with time shifts and masking
5. Train for up to 20 epochs with early stopping on validation macro F1

## Results

| Model | Split | Accuracy | Macro F1 |
|---|---|---|---|
| Logistic Regression | Random | 48.1% | 0.477 |
| Logistic Regression | Speaker-independent | 44.1% | 0.433 |
| **CNN** | **Speaker-independent** | **53.4%** | **0.515** |

The test set has 1,362 clips from 18 unseen speakers.

- The CNN beats the baseline by about 9 percentage points on unseen speakers.
- The baseline scores 4 points higher on a random split, where the same
  voices appear in training and testing.

### Confusion matrix
![Normalized confusion matrix](images/confusion_matrix.png)

| Emotion | Recall |
|---|---|
| Sad | 77% |
| Angry | 75% |
| Neutral | 69% |
| Happy | 45% |
| Disgust | 31% |
| Fear | 26% |

- Sad, angry and neutral are recognised best.
- Fear is often mistaken for sad (41% of fear clips).
- Disgust is spread across sad, neutral and angry.
- Happy is sometimes mistaken for angry (21%).

## Run
```
git clone https://github.com/samoff04/CodeAlpha_SER.git
cd CodeAlpha_SER
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```
Place the audio in `data/ravdess/` and `data/crema/`, then:
```
python src/data.py
python src/train.py
streamlit run app.py
```

## Limitations
- Weak on fear and disgust
- Acted emotions differ from real conversations
- English only
- Not suitable for judging a real person's emotional state

## Future work
- Try pretrained speech models such as wav2vec 2.0
- Add pitch and energy features

## Author
Samarth Varshney