# Handwritten Digit Recognizer

A website that reads handwritten digits. Upload a photo of a digit from 0 to 9, or draw one on the page, and a neural network trained on MNIST tells you which digit it is and how confident it is.

**Live website: [handwritten-digit-recognizer-nmnu.onrender.com](https://handwritten-digit-recognizer-nmnu.onrender.com)**

The site runs on a free plan that sleeps when idle, so the first visit can take about a minute to load.

![A photo of a handwritten 3, recognized as a 3](docs/screenshot.png)

## Features

- Upload a PNG, JPEG or WebP image, or draw with a mouse or finger
- Shows the probability of every digit and the cleaned-up image the model saw
- Handles shadows, off-centre digits, and light or dark backgrounds
- Works on phones and in dark mode
- Processes images in memory and does not save them

## Results

| Check | Accuracy |
|---|---|
| MNIST test set (10,000 images) | **99.59%** |
| Simulated photos made from 1,000 test digits, through the full website pipeline | 99.4% |

The test set was not used for training or for choosing the model. Accuracy on real photos has not been measured and may be lower.

<details>
<summary>Confusion matrix</summary>

![Confusion matrix of test set predictions](artifacts/confusion_matrix.png)

</details>

## Tech stack

| Part | Tools |
|---|---|
| Training | Python, PyTorch |
| Model | Convolutional neural network, exported to ONNX (879 KB) |
| Backend | FastAPI, ONNX Runtime, Pillow, NumPy |
| Frontend | HTML, CSS, JavaScript |
| Tests | pytest |
| Hosting | Render |

## How it works

1. The browser sends the image to `POST /predict`.
2. [`app/preprocess.py`](app/preprocess.py) finds the digit, removes shadows and specks, and turns it into a centred 28x28 white-on-black image like those in MNIST.
3. The model returns a probability for each digit, and the page shows the result.

## Run it locally

You need Python 3.12. In the project folder:

```bash
python -m venv .venv
.venv\Scripts\activate         # Windows
source .venv/bin/activate      # macOS or Linux
pip install -r requirements.txt
uvicorn app.main:app --port 8000
```

Use only the `activate` line for your system, then open http://localhost:8000.

## Train the model yourself

```bash
pip install -r requirements-train.txt
python training/download_data.py
python training/train.py
python training/evaluate.py
python -m pytest
```

This downloads the [MNIST dataset from Kaggle](https://www.kaggle.com/datasets/hojjatk/mnist-dataset), trains the model on the CPU in a few minutes, and writes the model and its results to `artifacts/`.

## API

Send the raw image as the request body, up to 5 MB:

```bash
curl --data-binary @digit.png http://localhost:8000/predict
```

The response contains `digit`, `confidence`, `sure`, `probabilities` and `model_input` (the cleaned image as a data URL). `GET /health` reports whether the server is running.

## Project structure

```
app/          web server, image cleanup and web page
training/     download, train and evaluate the model
artifacts/    trained model and results
tests/        automated tests
render.yaml   Render deployment settings
```

## Limits

- One digit per image. Letters and other shapes are still read as a digit.
- Dark pen on plain paper works best.
