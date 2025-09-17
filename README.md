# Emotion Classifier

A simple and effective text emotion classifier built with PyTorch and Streamlit. This project uses the [dair-ai/emotion](https://huggingface.co/datasets/dair-ai/emotion) dataset to train an LSTM-based neural network, allowing you to quickly detect the emotional tone of any sentence.

## Features

- **Trainable LSTM Model:** Classifies text into multiple emotions such as joy, sadness, anger, fear, love, and surprise.
- **Web Interface:** User-friendly Streamlit app for instant emotion detection.
- **High Accuracy:** Achieves more than 94% accuracy on benchmark data.
- **Easily Extendable:** Add new datasets or upgrade the model architecture with minimal changes.

## Project Structure

```
emotion-classifier/
├── app.py                      # Streamlit web app
├── download_emotion_dataset.py # Script to download/prepare dataset
├── evaluate.py                 # Model evaluation script
├── train.py                    # Model training script
├── requirements.txt            # Python dependencies
├── data/
│   └── emotions.csv            # Main dataset
├── models/
│   ├── lstm_model.py           # LSTM model definition
│   ├── lstm_checkpoint.pth     # Trained model weights
```

## Getting Started

### 1. Clone the Repository

```bash
git clone https://github.com/henrique99sl/emotion-classifier.git
cd emotion-classifier
```

### 2. Install Dependencies

Install the necessary Python packages:

```bash
pip install -r requirements.txt
```

### 3. Download and Prepare the Dataset

Run the dataset download script:

```bash
python download_emotion_dataset.py
```

This will download, process, and save the dataset as `data/emotions.csv`.

### 4. Train the Model

Train the model using the following command:

```bash
python train.py
```

The trained model weights will be saved to `models/lstm_checkpoint.pth`.

### 5. Evaluate the Model

(Optional) Evaluate the model's accuracy:

```bash
python evaluate.py
```

### 6. Run the Web App

Start the Streamlit app:

```bash
streamlit run app.py
```

Visit [http://localhost:8501](http://localhost:8501) in your browser to use the emotion classifier.

## Example Usage

- Enter a sentence in English into the app and click "Classify".
- The app will display the predicted emotion, e.g.:
  - **Input:** "I am so happy today!"
  - **Predicted emotion:** Joy

## Customization

- **New Datasets:** Adapt `download_emotion_dataset.py` to load your own data.
- **Model Improvements:** Modify `models/lstm_model.py` for more layers or different architectures.
- **Language Support:** Translate the dataset and retrain for other languages.

## Contributing

Pull requests are welcome! For major changes, please open an issue first to discuss what you would like to change.

## License

[MIT](LICENSE)

---

Made with ❤️ by [henrique99sl](https://github.com/henrique99sl)