# Alphabet Sign Language Recognition

## Setup
```bash
pip install -r requirements.txt
```

## Usage
1. Run `python collect_data.py` and press keys `A-Z` to record hand pose samples into `sign_language_data.csv` (press `Q` to quit).
2. Run `python train_and_recognition.py` to train the classifier and start real-time sign recognition.
   - `SPACE`: Append detected letter to caption
   - `BACKSPACE` or `C`: Clear caption
   - `Q`: Quit
