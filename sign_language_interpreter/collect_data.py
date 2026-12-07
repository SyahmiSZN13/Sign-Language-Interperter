import csv
import os
import cv2
import mediapipe as mp

CSV_PATH = "sign_language_data.csv"

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils


def extract_normalized_landmarks(hand_landmarks):
    base = hand_landmarks.landmark[0]
    features = []
    for lm in hand_landmarks.landmark:
        features.extend([lm.x - base.x, lm.y - base.y, lm.z - base.z])
    return features


def main():
    cap = cv2.VideoCapture(0)
    file_exists = os.path.exists(CSV_PATH)

    with mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=1,
        min_detection_confidence=0.6,
        min_tracking_confidence=0.5,
    ) as hands, open(CSV_PATH, mode="a", newline="") as f:
        writer = csv.writer(f)
        if not file_exists:
            header = ["label"]
            for i in range(21):
                header.extend([f"x{i}", f"y{i}", f"z{i}"])
            writer.writerow(header)

        print("Press a letter key (A-Z) to save the current hand pose. Press 'Q' to quit.")

        while True:
            success, frame = cap.read()
            if not success:
                continue

            frame = cv2.flip(frame, 1)
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = hands.process(rgb_frame)

            features = None
            if results.multi_hand_landmarks:
                hand_landmarks = results.multi_hand_landmarks[0]
                mp_draw.draw_landmarks(
                    frame, hand_landmarks, mp_hands.HAND_CONNECTIONS
                )
                features = extract_normalized_landmarks(hand_landmarks)

            cv2.putText(
                frame,
                "Press A-Z to save sample | Q to quit",
                (15, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2,
            )
            cv2.imshow("Collect Sign Data", frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if features is not None and ord("a") <= key <= ord("z"):
                label = chr(key).upper()
                writer.writerow([label] + features)
                f.flush()
                print(f"Saved sample for sign: {label}")

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
