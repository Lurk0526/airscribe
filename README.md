# AirScribe — Write in the air. Be understood.

An accessibility communication aid that turns handwriting into text and speech, entirely inside the browser. Draw a character on the canvas — or write it in the air in front of your webcam — and an on-device AI model recognizes it, builds your message character by character, and reads it aloud.

**Live demo:** (deployed URL added at submission)
**Video walkthrough:** (link added at submission)

## Who it's for

People who cannot comfortably type or speak — for example someone recovering from a stroke, living with ALS or cerebral palsy, or temporarily unable to talk after throat surgery — often can still move a hand or a finger. AirScribe gives them a zero-install, zero-cost way to "write" a message and have it spoken, using only a laptop they already own. Because everything runs locally, it also works offline and never uploads camera frames or handwriting anywhere.

## How it works

1. **Input — two modes**
   - *Canvas mode:* draw one character with mouse, touch, or stylus.
   - *Air-write mode:* MediaPipe Hands tracks 21 hand landmarks from the webcam; pinching thumb and index finger together is "pen down". Opening the hand triggers recognition.
2. **Preprocessing:** the stroke image is cropped to its ink bounding box, scaled into a 20×20 box inside a 28×28 frame, centered on its ink centroid, inverted and normalized — the classic MNIST-style pipeline.
3. **Recognition:** a compact CNN I designed and trained myself for this event (3 convolutional blocks with batch normalization, ~120k parameters) classifies the character into 47 classes (digits 0–9 + letters, EMNIST Balanced label set). It shows the **top-3 candidates with confidences**; the best guess is appended automatically, and tapping another candidate corrects it — a deliberate design choice for a model that honestly confuses similar shapes.
4. **Output:** the message strip accumulates characters; the browser's built-in speech synthesis speaks it aloud.

## The AI

- **Model:** custom CNN trained from scratch on **EMNIST Balanced** (Cohen, Afshar, Tapson & van Schaik, 2017; 131,600 handwritten characters, 47 classes). Training used PyTorch with random affine augmentation and a OneCycle learning-rate schedule; final held-out test accuracy and the top confusion pairs are reported in `model/model_meta.json` and in the Devpost write-up.
- **Inference:** ONNX Runtime Web (WASM) — the exported ONNX model is under 1 MB and runs fully client-side.
- **Hand tracking:** MediaPipe Hands (Google) via CDN.
- **Speech:** Web Speech API (`speechSynthesis`), built into the browser.

## Testing

- Model evaluated on the full EMNIST Balanced held-out test split (18,800 characters); accuracy and top-10 confusion pairs recorded in `model/model_meta.json`.
- End-to-end manual tests in desktop Chrome: canvas mode with mouse-drawn characters (including the in-app one-click examples H / i / 5 / a), air mode with a webcam under normal room lighting.
- Failure cases found while testing (also shown in the app itself): similar-shape confusion (O/0, I/l/1, S/5), cursive/joined strokes unsupported, air mode degrades in low light or cluttered backgrounds.

## Stack

Vanilla HTML/CSS/JavaScript (no framework, no build step) · PyTorch (training) · ONNX / ONNX Runtime Web · MediaPipe Hands · Web Speech API.

## What was built during the event vs. pre-existing

- **Built during the event:** the CNN architecture and training pipeline, the trained model, all preprocessing code, the full web app (both input modes, candidate-correction UX, message/speech features), documentation and demo materials.
- **Pre-existing / third-party (credited):** EMNIST dataset, PyTorch, ONNX Runtime Web, MediaPipe Hands, browser speech synthesis.
- **AI assistance disclosure:** this project was developed with the help of an AI coding assistant (Muse), directed and reviewed by the entrant. The assistant helped write and debug code and documentation. Model design choices, testing, and all submitted claims were verified against actual runs.

## Running locally

```bash
cd app && python3 -m http.server 8000
# open http://localhost:8000
```

Retraining (optional):

```bash
python3 -m venv ml-venv && ./ml-venv/bin/pip install --index-url https://download.pytorch.org/whl/cpu torch torchvision
./ml-venv/bin/pip install onnx onnxruntime numpy pillow
./ml-venv/bin/python train.py   # downloads EMNIST, trains, exports model/emnist_cnn.onnx
```

## License

MIT for the code written for this project. EMNIST is distributed by NIST for research use; MediaPipe and ONNX Runtime are Apache-2.0.
