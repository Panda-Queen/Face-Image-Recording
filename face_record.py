import cv2
import os
import mediapipe as mp
import numpy as np
import time

def create_folder(folder_path):
    if not os.path.exists(folder_path):
        os.makedirs(folder_path)

def is_blurry(image, threshold=100):
    """Estimate blur using the variance of the Laplacian. Lower = blurrier."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    lap = cv2.Laplacian(gray, cv2.CV_64F)
    variance = lap.var()
    return variance < threshold

def record_face_images(output_dir, max_images=100, total_time=20):
    mp_face_detection = mp.solutions.face_detection
    mp_drawing = mp.solutions.drawing_utils

    user_name = input("Please enter your name: ").strip()
    if not user_name:
        print("Name cannot be empty. Exiting.")
        return

    create_folder(output_dir)

    cap = cv2.VideoCapture(0)
    frame_interval = total_time / max_images  # seconds per image

    with mp_face_detection.FaceDetection(model_selection=0, min_detection_confidence=0.5) as face_detection:
        count = 0
        last_capture_time = 0
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            current_time = time.time()
            elapsed_since_last_capture = current_time - last_capture_time

            image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = face_detection.process(image_rgb)

            # Only capture if enough time has passed since last capture
            if elapsed_since_last_capture >= frame_interval and results.detections:
                for detection in results.detections:
                    mp_drawing.draw_detection(frame, detection)

                    bboxC = detection.location_data.relative_bounding_box
                    ih, iw, _ = frame.shape
                    x_min = int(bboxC.xmin * iw)
                    y_min = int(bboxC.ymin * ih)
                    w = int(bboxC.width * iw)
                    h = int(bboxC.height * ih)

                    # Adjust bounding box to include chin to hair (taller crop)
                    extend_top = int(0.5 * h)     # 50% above bbox
                    extend_bottom = int(0.3 * h)  # 30% below bbox

                    x1 = max(x_min - 20, 0)
                    y1 = max(y_min - extend_top, 0)
                    x2 = min(x_min + w + 20, iw)
                    y2 = min(y_min + h + extend_bottom, ih)

                    face_img = frame[y1:y2, x1:x2]

                    if is_blurry(face_img, threshold=100):
                        cv2.putText(frame, "Blurry - Skipping", (10, 70),
                                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                        continue

                    img_path = os.path.join(output_dir, f"{user_name}_{count:03d}.jpg")
                    cv2.imwrite(img_path, face_img)
                    count += 1
                    last_capture_time = current_time

                    cv2.putText(frame, f"Images Captured: {count}", (10, 30),
                                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

                    if count >= max_images:
                        print("Reached max images. Stopping.")
                        cap.release()
                        cv2.destroyAllWindows()
                        return

            cv2.imshow('Face Image Recorder', frame)
            if cv2.waitKey(1) & 0xFF == 27:  # ESC to exit early
                break

    cap.release()
    cv2.destroyAllWindows()

def main():
    base_dir = "face_dataset"
    output_dir = os.path.join(base_dir, "all_images")
    record_face_images(output_dir, max_images=100, total_time=20)

if __name__ == "__main__":
    main()
