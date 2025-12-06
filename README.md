# Hand Tracking POC

Prototype for **real-time hand proximity detection** using only **classical computer vision** (no MediaPipe / OpenPose / cloud APIs).

The system tracks a colored hand region from the webcam, measures its distance to a **virtual object** on the screen, and classifies the interaction as:

- `SAFE` – hand far from the object  
- `WARNING` – hand approaching the object  
- `DANGER` – hand very close / touching the virtual boundary  

In the `DANGER` state, a large **“DANGER DANGER”** warning is overlaid on the video.

---

## 1. Features

- Real-time webcam capture (CPU only)
- Color-based hand detection using:
  - HSV color space
  - Thresholding (`cv2.inRange`)
  - Morphological filtering (open + dilate)
  - Contour detection + centroid calculation
- Virtual object (rectangle) drawn on the frame
- Distance computation from hand centroid to rectangle
- Distance-based state logic:
  - `SAFE`, `WARNING`, `DANGER`
- Visual overlay:
  - Current state text
  - Rectangle color changes (green / yellow / red)
  - Big “DANGER DANGER” text in danger zone
- Simple, dependency-light Python code (OpenCV + NumPy only)

> **Note:** For robustness and simplicity, the POC assumes the user wears/holds a **distinct colored object** (e.g., blue glove or paper) on the hand.

---

## 2. Requirements

- Python 3.8+  
- Webcam (built-in or USB)
- Libraries:
  - `opencv-python`
  - `numpy`

Install dependencies:

```bash
pip install opencv-python numpy
