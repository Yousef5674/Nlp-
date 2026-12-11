"""
Streamlit app: COVID-19 tweet sentiment (RNN / LSTM / DistilBERT)
Run with:  streamlit run app.py
Expects the folder produced by the notebook:  saved_models/
"""
import os
import json
import pickle

import numpy as np
import pandas as pd
import streamlit as st

from text_utils import preprocess_text, light_clean

SAVE_DIR = "saved_models"
BERT_DIR = os.path.join(SAVE_DIR, "bert_sentiment_model")

MODEL_FILES = {
    "LSTM (BiLSTM)": os.path.join(SAVE_DIR, "lstm_model.keras"),
    "Simple RNN (baseline)": os.path.join(SAVE_DIR, "rnn_model.keras"),
    "DistilBERT": BERT_DIR,
}

st.set_page_config(page_title="COVID-19 Tweet Sentiment", page_icon="🦠", layout="centered")


# ---------- cached loaders (heavy libs are imported lazily) ----------
@st.cache_resource
def load_shared():
    with open(os.path.join(SAVE_DIR, "label_encoder.pkl"), "rb") as f:
        label_encoder = pickle.load(f)
    with open(os.path.join(SAVE_DIR, "keras_tokenizer.pkl"), "rb") as f:
        keras_tokenizer = pickle.load(f)
    with open(os.path.join(SAVE_DIR, "sequence_config.json")) as f:
        seq_cfg = json.load(f)
    return label_encoder, keras_tokenizer, seq_cfg


@st.cache_resource
def load_keras_model(path):
    from tensorflow.keras.models import load_model
    return load_model(path)


@st.cache_resource
def load_bert(path):
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    tok = AutoTokenizer.from_pretrained(path)
    mdl = AutoModelForSequenceClassification.from_pretrained(path)
    mdl.eval()
    return tok, mdl


# ---------- prediction functions: return a probability vector ----------
def predict_keras(text, model_path, keras_tokenizer, seq_cfg):
    from tensorflow.keras.preprocessing.sequence import pad_sequences
    cleaned = preprocess_text(text)                       # 1) preprocessing
    seq = keras_tokenizer.texts_to_sequences([cleaned])   # 2) Keras tokenizer
    pad = pad_sequences(seq, maxlen=seq_cfg["max_len"],   # 3) padding
                        padding=seq_cfg["padding"], truncating=seq_cfg["truncating"])
    model = load_keras_model(model_path)
    return model.predict(pad, verbose=0)[0]               # 4) prediction


def predict_bert(text, model_path, max_length=128):
    import torch
    tok, mdl = load_bert(model_path)
    enc = tok(light_clean(text), return_tensors="pt", truncation=True, max_length=max_length)
    with torch.no_grad():
        logits = mdl(**enc).logits
    return torch.softmax(logits, dim=-1).numpy()[0]


# ---------- UI ----------
st.title("🦠 COVID-19 Tweet Sentiment Analyzer")
st.caption("Compare an RNN, a BiLSTM and a fine-tuned DistilBERT on the same text.")

if not os.path.isdir(SAVE_DIR):
    st.error(f"Folder '{SAVE_DIR}/' not found. Run the notebook first to train and save the models.")
    st.stop()

available = {name: p for name, p in MODEL_FILES.items() if os.path.exists(p)}
if not available:
    st.error("No trained models found inside saved_models/.")
    st.stop()

label_encoder, keras_tokenizer, seq_cfg = load_shared()

text = st.text_area("Enter a tweet or any text:", height=140,
                    placeholder="e.g. Grocery stores are doing an amazing job during this crisis!")
model_name = st.selectbox("Choose a model:", list(available.keys()))

if st.button("Predict", type="primary"):
    if not text.strip():
        st.warning("Please enter some text first.")
    else:
        with st.spinner("Predicting..."):
            if model_name == "DistilBERT":
                probs = predict_bert(text, available[model_name])
            else:
                probs = predict_keras(text, available[model_name], keras_tokenizer, seq_cfg)

        classes = list(label_encoder.classes_)
        best = int(np.argmax(probs))
        emoji_map = {"Negative": "😠", "Neutral": "😐", "Positive": "😊"}

        st.subheader(f"Predicted sentiment: {classes[best]} {emoji_map.get(classes[best], '')}")
        st.metric("Confidence", f"{probs[best] * 100:.1f}%")

        st.write("**Class probabilities**")
        prob_df = pd.DataFrame({"Probability": probs}, index=classes)
        st.bar_chart(prob_df)
        st.dataframe(prob_df.style.format("{:.4f}"))

        if model_name != "DistilBERT":
            with st.expander("Show cleaned text (what the model actually saw)"):
                st.code(preprocess_text(text))
