# Digit Recognizer

![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.21-FF6F00?logo=tensorflow&logoColor=white)
![Keras](https://img.shields.io/badge/Keras-3-D00000?logo=keras&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?logo=numpy&logoColor=white)
![SciPy](https://img.shields.io/badge/SciPy-8CAAE6?logo=scipy&logoColor=white)
![Pillow](https://img.shields.io/badge/Pillow-image%20processing-informational)
![Tkinter](https://img.shields.io/badge/Tkinter-GUI-informational)
![MNIST](https://img.shields.io/badge/Dataset-MNIST-lightgrey)
![License: MIT](https://img.shields.io/badge/License-MIT-green)

Draw a digit (0–9) with your mouse and a neural network trained on MNIST guesses it live, while you draw. Next to the canvas you can watch the network think: its 128 hidden neurons light up as they fire, and lines show which ones are voting for the current guess.

## How it works

1. **Train** (`train.py`): a small Keras network learns from the 60,000 handwritten digits in MNIST and is saved to `models/digit_model.keras`.
2. **Draw** (`app.py`): a Tkinter app records your drawing on a 280×280 canvas.
3. **Preprocess**: the drawing is cropped, scaled into a 20×20 box and centred on a 28×28 frame, the same format as the MNIST images.
4. **Predict**: the model returns a probability for each digit, about 20 times a second while you draw.

## The model

| Layer          | Output | Parameters |
|----------------|--------|-----------:|
| Input          | 28×28  | 0          |
| Flatten        | 784    | 0          |
| Dense (ReLU)   | 128    | 100,480    |
| Dense (softmax)| 10     | 1,290      |
| **Total**      |        | **101,770**|

It trains for 5 epochs with the Adam optimizer, holding back 10% of the training images to check accuracy after each epoch.

## Getting started

Tested on Python 3.13. Tkinter comes with Python on Windows and with the python.org installers. If `python -m tkinter` gives an error, install it first: `brew install python-tk` on macOS with Homebrew, or `sudo apt install python3-tk` on Ubuntu/Debian.

```bash
git clone https://github.com/JackMagee21/Digit-Prediction.git
cd Digit-Prediction
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

A trained model is already included in `models/`, so you can run the app straight away:

```bash
python app.py
```

To retrain the model yourself (MNIST downloads automatically on the first run):

```bash
python train.py
```

## Using the app

- Draw a digit in the black box with the left mouse button.
- The guess and its confidence update as you draw.
- Click **Clear** or press **Esc** to start again.

## Project structure

```
app.py            Drawing app with the live network view
train.py          Builds, trains and saves the model
explore.ipynb     Notebook for exploring the MNIST data
models/           The trained model
requirements.txt  Python dependencies
```

## Built with

TensorFlow / Keras, NumPy, Pillow, SciPy and Tkinter.

## License

MIT. See [LICENSE](LICENSE).
