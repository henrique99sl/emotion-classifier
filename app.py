import streamlit as st
import torch
from models.lstm_model import LSTMClassifier
from train import tokenize, encode_text
import numpy as np

st.set_page_config(page_title="Emotion Text Classifier", page_icon=":smiley:", layout="centered")

# Custom CSS for style
st.markdown("""
    <style>
        .main {
            background-color: #f5f7fa;
        }
        .stTextArea textarea {
            font-size: 1.2em;
            min-height: 120px !important;
        }
        .emotion-result {
            font-size: 2em;
            color: #0072ff;
            font-weight: bold;
        }
        .footer {
            margin-top: 2em;
            color: #888;
            font-size: 0.9em;
            text-align: center;
        }
    </style>
""", unsafe_allow_html=True)

st.title("🧠 Emotion Text Classifier")

st.write(
    "Welcome! Enter a sentence below and click **Classify** to detect the predominant emotion. "
    "The model was trained on the [dair-ai/emotion](https://huggingface.co/datasets/dair-ai/emotion) dataset."
)

checkpoint = torch.load('models/lstm_checkpoint.pth', map_location=torch.device('cpu'))
vocab = checkpoint['vocab']
le = checkpoint['label_encoder']
max_len = checkpoint['max_len']

model = LSTMClassifier(len(vocab), 64, 128, len(le.classes_))
model.load_state_dict(checkpoint['model'])
model.eval()

text = st.text_area("Enter a sentence to analyze the emotion:")

if st.button("Classify"):
    if text.strip() == "":
        st.warning("Please enter a sentence!")
    else:
        tokens = encode_text(text, vocab, max_len)
        input_tensor = torch.tensor([tokens])
        with torch.no_grad():
            output = model(input_tensor)
            pred = np.argmax(output.numpy())
            emotion = le.inverse_transform([pred])[0].capitalize()
        st.markdown(f"<div class='emotion-result'>Predicted emotion: <span>{emotion}</span></div>", unsafe_allow_html=True)

st.markdown(
    "<div class='footer'>Made with ❤️ using PyTorch and Streamlit | <a href='https://github.com/henrique99sl' target='_blank'>GitHub</a></div>",
    unsafe_allow_html=True
)