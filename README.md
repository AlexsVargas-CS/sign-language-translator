# ASL Interpreter: Static Letter Recognition

This is a group project for **CSC 4880 (formerly CSC 480), Artificial Intelligence**,
at Cal Poly San Luis Obispo, Fall 2026. Instructor: **Dr. Rodrigo Canaan**.

The project looks at a hand sign in a photo or a webcam frame and predicts which of the
24 static ASL letters it is. That is A to Y without J and Z, because those two need motion.

We trained three models and compared them on photos of a signer the models had never seen.

## Results

| Model | Notebook | What the model sees | Validation | Outside test |
|---|---|---|---|---|
| A. CNN on raw images | `notebooks/model_a_cnn_raw_images.ipynb` | 128×128 photo | 98.7% | **10.1%** (720 photos) |
| B. Landmarks + MLP | `notebooks/model_b_landmarks_mlp.ipynb` | 60 hand-landmark numbers | 95.3% | **92.5%** (683 photos) |
| C. Landmarks + 1D CNN | `notebooks/model_c_landmarks_cnn1d.ipynb` | the same 60 numbers | 92.4% | **81.8%** (683 photos) |

- **Outside test** is the Kaggle "ASL Alphabet Test" set. It has 30 photos per letter from a different signer in different rooms.
- MediaPipe found a hand in 683 of the 720 test photos. Models B and C are scored on those 683.
- Model A scored high on validation because its random split put near-identical video frames on both sides. It learned the backgrounds, not the hands.
- Models B and C split by frame number instead. Frames below 2401 train and the rest validate, so near-copies stay on one side.
- Macro F1 on the outside test: 0.921 for Model B and 0.809 for Model C.
- Hardest letters for Model B on the outside test: N (0.46), V (0.52) and C (0.68).

Every number above is printed in the saved output of its notebook, with per-letter accuracy.
Models B and C also show training curves and confusion matrices. Open a notebook on GitHub
to see them without running anything.

## How it works

```
Image  ->  MediaPipe Hand Landmarker  ->  Normalize  ->  Model  ->  Letter
           21 hand points (x, y, z)       63 numbers                1 of 24
```

- **Normalize:** subtract the wrist from every point, then divide by the distance from the wrist to the middle knuckle. See `normalizeLandmarks` in `mediapipe/asl_interpreter.py`.
- The wrist is always (0, 0, 0) after that, so the notebooks drop it and feed the model 60 numbers.
- **Model A:** three convolution blocks (32, 64, 128 filters), then 256 -> 24. It uses raw pixels and no MediaPipe.
- **Model B:** 60 -> 128 -> 64 -> 24 with ReLU and dropout 0.3 (17,624 weights). Training batches get a small random rotation, scale and jitter.
- **Model C:** two 1D convolutions (32 and 64 filters) with ReLU and dropout 0.3, average pooling, then 24 outputs.

## Repo layout

```
notebooks/
  model_a_cnn_raw_images.ipynb    Model A: train and test the raw-image CNN
  model_b_landmarks_mlp.ipynb     Model B: train and test the landmark MLP, plus a live webcam demo
  model_c_landmarks_cnn1d.ipynb   Model C: train and test the landmark 1D CNN, plus a live webcam demo
mediapipe/
  asl_interpreter.py              turns images into a landmark CSV, and a local webcam landmark viewer
  hand_landmarker.task            Google's MediaPipe hand model
  Dataset.csv                     sample landmark CSV (50 images per letter)
  alphabet_training_set/          Kaggle ASL Alphabet training images
docs/
  model_b_plan.md                 our original design plan for Model B
core/  training/  app/  tests/  spec/
                                  empty placeholders from the original plan
```

The working code is in `notebooks/` and `mediapipe/`.

## Setup

### Notebooks (Google Colab)

1. Open a notebook from `notebooks/` in [Google Colab](https://colab.research.google.com/).
2. Pick a GPU: Runtime -> Change runtime type -> T4 GPU.
3. Put the data in your Google Drive under `MyDrive/ASL-interp-Data/`:

   | File | Used by | Where it comes from |
   |---|---|---|
   | `ASL_alphabet.zip` | Model A | Kaggle "ASL Alphabet" download |
   | `Dataset.csv.xz` | Models B and C | landmark CSV of the training images (see below) |
   | `Test.csv` | Models B and C | landmark CSV of the outside test set (see below) |

4. Run every cell: Runtime -> Run all. The first cell asks to connect your Drive.

Colab already has PyTorch, pandas, scikit-learn and Matplotlib. The notebooks install
`kagglehub` and `mediapipe` themselves where they need them. Model A downloads the
outside test set on its own.

### Build the landmark CSVs (on your computer)

```
cd mediapipe
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install opencv-python mediapipe numpy
python asl_interpreter.py
```

The script reads `alphabet_training_set/<LETTER>/` and writes `Dataset.csv` with the
columns `label, filename, f0 ... f62`. The settings are at the top of the file:

| Setting | Default | Meaning |
|---|---|---|
| `training_dataset_dir` | `alphabet_training_set` | folder with one subfolder per letter |
| `output_csv` | `Dataset.csv` | file to write |
| `max_images_per_letter` | `50` | raise to `3000` to use every image |

- The `Dataset.csv` in this repo is the 50-per-letter sample. Our full run has 60,282 rows, and 55,368 are left after dropping J and Z.
- For `Test.csv`, download the outside test set, point `training_dataset_dir` at it, set `output_csv = "Test.csv"` and run the script again.
- Compress the training CSV with `xz Dataset.csv`, or change `TRAIN_CSV` in the notebook to `Dataset.csv`.

## How to run

### Train and test a model

Run the notebook top to bottom. The settings for Models B and C are in the first code cell:

| Setting | Default | Meaning |
|---|---|---|
| `DATA_DIR` | `/content/drive/MyDrive/ASL-interp-Data` | folder with the CSVs |
| `TRAIN_CSV`, `TEST_CSV` | `Dataset.csv.xz`, `Test.csv` | file names inside `DATA_DIR` |
| `EPOCHS` | 80 (Model B), 120 (Model C) | passes over the training data |
| `BATCH_SIZE` | 32 | rows per training step |
| `LR` | 1e-3 | learning rate for Adam |
| `SEED` | 42 | makes a run repeatable |
| `VAL_FRAME_START` | 2401 | frames at or above this number go to validation |
| `DROP_Z`, `MIRROR_AUG` | `False` | experiments we left off for the reported results |

The best weights are saved to `ASL-interp-Data/model_mlp/` as `letter_mlp.pt` (Model B)
or `letter_cnn.pt` (Model C).

Model A sets its values in the code cells: 128×128 images, batch size 64, 5 epochs,
learning rate 0.001 and a random 50/50 split with seed 42. It saves `asl_cnn_24.pt`.

### Live webcam demo (Models B and C)

The last cell of each landmark notebook runs a webcam demo inside Colab.

1. Run every cell above it first, so the trained model is loaded.
2. Run the last cell and allow camera access.
3. Hold up a letter. The guess shows on the video, and a letter that stays steady is added to the spelled word.
4. Click **Stop** under the video to end.

You can tune it with `run_webcam(smooth=8, min_conf=0.6, hold=12)`:

- `smooth`: how many frames vote on the shown letter
- `min_conf`: guesses below this confidence are ignored
- `hold`: how many frames a letter must stay steady before it is added to the word

### Local webcam landmark viewer

`mediapipe/asl_interpreter.py` also has `handDetectionLive()`. It opens your webcam and
draws the hand points. Call it at the bottom of the file in place of `createCSVDataset()`.
Press `q` to quit.

## Reproduce the results

1. **Model A:** run `model_a_cnn_raw_images.ipynb`. The training cell prints validation accuracy per epoch. The last cell prints the outside test accuracy and a score for each letter.
2. **Model B:** run `model_b_landmarks_mlp.ipynb`. "Training the Model" prints validation accuracy. "Testing the Model" prints the outside test accuracy, macro F1, the weakest letters and the confusion matrix.
3. **Model C:** do the same with `model_c_landmarks_cnn1d.ipynb`.

All runs use seed 42. Small differences between runs are normal on a GPU.

## Known limits

- J and Z are left out because they need motion.
- Test photos where MediaPipe finds no hand (37 of 720) are skipped for Models B and C.
- Model C reshapes the 60 numbers into 30 pairs, so a pair can mix coordinates from two landmarks.
- The Model C notebook started as a copy of Model B, so some of its headings still say "MLP".

## Credits

- [MediaPipe Hand Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker) by Google, for finding the 21 hand points
- [PyTorch](https://pytorch.org/) and torchvision, for the models and training
- scikit-learn, for macro F1 and the confusion matrix
- NumPy, pandas, Matplotlib, OpenCV, Pillow and kagglehub
- Google Colab, for training on a GPU
- Training data: [ASL Alphabet](https://www.kaggle.com/datasets/grassknoted/asl-alphabet) on Kaggle
- Outside test data: [ASL Alphabet Test](https://www.kaggle.com/datasets/danrasband/asl-alphabet-test) on Kaggle

## AI use

The course allows AI tools on the group project when they are cited. We used Claude
(Anthropic) to help write and debug parts of the notebook code and to draft this README.
The team is responsible for all code and results.
