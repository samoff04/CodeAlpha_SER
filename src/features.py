import librosa
import numpy as np

SAMPLE_RATE = 16000
SECONDS = 3
N_MFCC = 40


def extract_mfcc(source):
    audio, _ = librosa.load(source, sr=SAMPLE_RATE)
    audio, _ = librosa.effects.trim(audio, top_db=30)
    audio = librosa.util.fix_length(audio, size=SAMPLE_RATE * SECONDS)
    mfcc = librosa.feature.mfcc(y=audio, sr=SAMPLE_RATE, n_mfcc=N_MFCC)
    return mfcc.astype(np.float32)