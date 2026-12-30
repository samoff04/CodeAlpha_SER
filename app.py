import io
import sys
from pathlib import Path

import pandas as pd
import streamlit as st
import torch

ROOT = Path(__file__).parent
sys.path.append(str(ROOT / "src"))

from data import EMOTIONS
from features import extract_mfcc
from model import EmotionCNN


@st.cache_resource
def load_model():
    saved = torch.load(ROOT / "models" / "model.pt", weights_only=True)
    model = EmotionCNN(len(EMOTIONS))
    model.load_state_dict(saved["state"])
    model.eval()
    return model, saved["mean"], saved["std"]


model, mean, std = load_model()

st.title("Speech Emotion Recognition")
file = st.file_uploader("Upload a short speech clip", type=["wav"])

if file:
    st.audio(file)
    mfcc = torch.from_numpy(extract_mfcc(io.BytesIO(file.getvalue())))
    inputs = ((mfcc.unsqueeze(0) - mean) / std).unsqueeze(1)

    with torch.no_grad():
        probabilities = model(inputs).softmax(1)[0].numpy()

    st.metric("Predicted emotion", EMOTIONS[probabilities.argmax()].title())
    st.bar_chart(pd.Series(probabilities, index=EMOTIONS))