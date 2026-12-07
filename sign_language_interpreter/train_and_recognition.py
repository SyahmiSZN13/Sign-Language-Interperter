import os
import cv2
import mediapipe as mp
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

CSV_PATH = "sign_language_data.csv"

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils


def extract_normalized_landmarks(hand_landmarks):
    base = hand_landmarks.landmark[0]
    features = []
    for lm in hand_landmarks.landmark:
        features.extend([lm.x - base.x, lm.y - base.y, lm.z - base.z])
    return features


def train_model(csv_path):
    if not os.path.exists(csv_path):
        raise FileNotFoundError(
            f"Dataset '{csv_path}' not found. Run collect_data.py first."
        )

    data = np.loadtxt(csv_path, delimiter=",", skiprows=1, dtype=str)
    if data.ndim == 1:
        data = data.reshape(1, -1)

    labels = data[:, 0]
    X = data[:, 1:].astype(np.float32)

    if len(np.unique(labels)) > 1 and len(labels) >= 10:
        X_train, X_test, y_train, y_test = train_test_split(
            X, labels, test_size=0.2, random_state=42, stratify=labels
        )
        model = RandomForestClassifier(n_estimators=150, random_state=42)
        model.fit(X_train, y_train)
        acc = model.score(X_test, y_test)
        print(f"Model trained successfully! Validation accuracy: {acc:.2%}")
    else:
        model = RandomForestClassifier(n_estimators=150, random_state=42)
        model.fit(X, labels)
        print("Model trained successfully!")

    return model


def draw_ui(frame, predicted_letter, current_sentence):
    h, w, _ = frame.shape
    header_h = 55
    footer_h = 55

    canvas = np.zeros((h + header_h + footer_h, w, 3), dtype=np.uint8)
    canvas[header_h : header_h + h, 0:w] = frame

    cv2.putText(
        canvas,
        f"Current Sign: {predicted_letter}",
        (15, 38),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.0,
        (0, 255, 120) if predicted_letter != "No Hand" else (200, 200, 200),
        2,
    )

    cv2.putText(
        canvas,
        f"Caption: {current_sentence}",
        (15, header_h + h + 36),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.85,
        (255, 255, 255),
        2,
    )

    return canvas


def main():
    model = train_model(CSV_PATH)
    cap = cv2.VideoCapture(0)
    current_sentence = ""

    print("--- ALPHABET RECOGNITION STARTED ---")
    print("Press 'SPACE' to add the detected letter to your sentence caption.")
    print("Press 'BACKSPACE' or 'C' to clear/reset the sentence.")
    print("Press 'Q' to quit.")

    with mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=1,
        min_detection_confidence=0.6,
        min_tracking_confidence=0.5,
    ) as hands:
        while True:
            success, frame = cap.read()
            if not success:
                continue

            frame = cv2.flip(frame, 1)
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = hands.process(rgb_frame)

            predicted_letter = "No Hand"

            if results.multi_hand_landmarks:
                hand_landmarks = results.multi_hand_landmarks[0]
                mp_draw.draw_landmarks(
                    frame, hand_landmarks, mp_hands.HAND_CONNECTIONS
                )
                features = np.array(
                    extract_normalized_landmarks(hand_landmarks), dtype=np.float32
                ).reshape(1, -1)
                predicted_letter = str(model.predict(features)[0])

            ui_frame = draw_ui(frame, predicted_letter, current_sentence)
            cv2.imshow("Alphabet Sign Language Recognition", ui_frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            elif key == 32:  # Spacebar
                if predicted_letter != "No Hand":
                    current_sentence += predicted_letter
            elif key in (8, ord("c")):  # Backspace or 'c'
                current_sentence = ""

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
