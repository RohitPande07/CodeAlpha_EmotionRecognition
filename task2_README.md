# Emotion Recognition from Speech (CodeAlpha Task 2)

Classifies speech into 8 emotions (neutral, calm, happy, sad, angry, fearful, disgust,
surprised) using MFCC features and a 1D CNN.

Dataset: RAVDESS, speech audio only (`Audio_Speech_Actors_01-24.zip`)
https://zenodo.org/records/1188976

## How to run
1. Download and unzip the dataset
2. `pip install -r requirements.txt`
3. `python emotion_recognition.py path/to/unzipped_folder`

Training is slow on CPU, so use a GPU runtime on Google Colab if you can.

## Output
- `emotion_model.keras` - trained model
- `training_curves.png` - accuracy and loss per epoch
- classification report and confusion matrix printed in the terminal

## Method
- Audio trimmed of silence and padded to 3 seconds
- 40 MFCC features per time frame
- Actors 1-18 for training, 19-20 validation, 21-24 test (test speakers are unseen)
- 3 Conv1D layers + dropout, softmax output over the 8 emotions

## Results
(add your accuracy and report here after running)
