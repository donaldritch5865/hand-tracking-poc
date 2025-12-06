import cv2
import numpy as np
import math

LOWER_COLOR = np.array([90, 80, 60])
UPPER_COLOR = np.array([130, 255, 255])

WARNING_DISTANCE = 150
DANGER_DISTANCE = 60


def point_to_rect_distance(px, py, x1, y1, x2, y2):
    if px < x1:
        dx = x1 - px
    elif px > x2:
        dx = px - x2
    else:
        dx = 0

    if py < y1:
        dy = y1 - py
    elif py > y2:
        dy = py - y2
    else:
        dy = 0

    return math.sqrt(dx * dx + dy * dy)


def classify_state(distance, danger_thresh, warning_thresh):
    if distance <= danger_thresh:
        return "DANGER"
    elif distance <= warning_thresh:
        return "WARNING"
    else:
        return "SAFE"


def init_camera():
    backend = cv2.CAP_AVFOUNDATION
    for idx in range(3):
        cap = cv2.VideoCapture(idx, backend)
        if not cap.isOpened():
            cap.release()
            continue
        ret, frame = cap.read()
        if ret and frame is not None and frame.mean() > 1.0:
            print(f"Using camera index {idx}")
            return cap
        cap.release()
    cap = cv2.VideoCapture(0, backend)
    return cap


def main():
    cap = init_camera()

    if not cap or not cap.isOpened():
        print("Error: Cannot open camera.")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    virtual_rect = None

    while True:
        ret, frame = cap.read()
        if not ret or frame is None:
            print("Error: Cannot read frame from camera.")
            break

        frame = cv2.flip(frame, 1)

        h, w = frame.shape[:2]

        if virtual_rect is None:
            rect_width = int(w * 0.2)
            rect_height = int(h * 0.3)
            x1 = int(w / 2 - rect_width / 2)
            y1 = int(h / 2 - rect_height / 2)
            x2 = x1 + rect_width
            y2 = y1 + rect_height
            virtual_rect = (x1, y1, x2, y2)

        x1, y1, x2, y2 = virtual_rect

        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, LOWER_COLOR, UPPER_COLOR)

        kernel = np.ones((5, 5), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=2)
        mask = cv2.morphologyEx(mask, cv2.MORPH_DILATE, kernel, iterations=2)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        distance_to_rect = None
        current_state = "NO HAND"

        if contours:
            largest_contour = max(contours, key=cv2.contourArea)
            if cv2.contourArea(largest_contour) > 1000:
                cv2.drawContours(frame, [largest_contour], -1, (255, 0, 0), 2)
                M = cv2.moments(largest_contour)
                if M["m00"] != 0:
                    cx = int(M["m10"] / M["m00"])
                    cy = int(M["m01"] / M["m00"])

                    cv2.circle(frame, (cx, cy), 7, (0, 255, 255), -1)
                    cv2.putText(frame, "Hand", (cx + 10, cy),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)

                    distance_to_rect = point_to_rect_distance(cx, cy, x1, y1, x2, y2)
                    current_state = classify_state(distance_to_rect, DANGER_DISTANCE, WARNING_DISTANCE)
                else:
                    current_state = "NO HAND"
            else:
                current_state = "NO HAND"
        else:
            current_state = "NO HAND"

        if current_state == "SAFE":
            rect_color = (0, 255, 0)
        elif current_state == "WARNING":
            rect_color = (0, 255, 255)
        elif current_state == "DANGER":
            rect_color = (0, 0, 255)
        else:
            rect_color = (200, 200, 200)

        cv2.rectangle(frame, (x1, y1), (x2, y2), rect_color, 3)

        if distance_to_rect is not None:
            cv2.putText(
                frame,
                f"Dist: {int(distance_to_rect)} px",
                (10, 70),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2,
            )

        cv2.putText(
            frame,
            f"STATE: {current_state}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            rect_color,
            3,
        )

        if current_state == "DANGER":
            cv2.putText(
                frame,
                "DANGER DANGER",
                (int(w * 0.15), int(h * 0.5)),
                cv2.FONT_HERSHEY_SIMPLEX,
                2.0,
                (0, 0, 255),
                5,
            )

        cv2.imshow("Hand Tracking POC", frame)
        cv2.imshow("Mask (thresholded color)", mask)

        key = cv2.waitKey(1) & 0xFF
        if key == 27:
            break
        elif key == ord('s'):
            cv2.imwrite("poc_frame.png", frame)
            print("Saved frame as poc_frame.png")

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
