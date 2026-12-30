# Speech Emotion Recognition

Recognises six emotions from speech: angry, disgust, fear, happy, neutral and sad.

## Data
- RAVDESS (CC BY-NC-SA 4.0)
- CREMA-D (Open Database License)

## Method
- MFCC features from 3-second clips
- Logistic Regression baseline and a CNN
- Speaker-independent split, compared with a random split

## Run
```
pip install -r requirements.txt
python src/data.py
python src/train.py
streamlit run app.py
```

## Limitations
- Trained on acted emotions, which differ from real conversations
- English only
- Educational project

## Author

Samarth Varshney