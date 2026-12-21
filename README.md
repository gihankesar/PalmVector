# PalmVector

**Computer Vision-Based Hand Gesture Recognition System
for Accessible Communication**

PalmVector is a computer vision and machine learning project
designed to recognize predefined hand gestures in real time
using a standard webcam.

The project investigates how geometric feature engineering
and supervised machine learning can improve gesture
recognition under varying environmental conditions.

## Project Status

Under active development.

## Objectives

- Detect and track hand landmarks in real time.
- Extract anatomically informed geometric features.
- Develop a palm-relative coordinate representation.
- Train and evaluate supervised classification models.
- Investigate recognition performance under variations
  in orientation, lighting and camera distance.
- Provide an accessible graphical user interface.

## Planned Recognition Pipeline

```mermaid
flowchart TD
    A[Webcam] --> B[Hand Detection]
    B --> C[Landmark Extraction]
    C --> D[Geometric Feature Engineering]
    D --> E[Machine Learning Classifier]
    E --> F[Gesture Prediction]
    F --> G[Graphical User Interface]
```

## Technology Stack

| Technology    | Purpose                           |
| ------------- | --------------------------------- |
| Python        | Application development           |
| OpenCV        | Camera input and image processing |
| MediaPipe     | Hand landmark detection           |
| NumPy         | Vector mathematics                |
| Scikit-learn  | Machine learning                  |
| Matplotlib    | Performance visualization         |
| CustomTkinter | Graphical user interface          |
| Pytest        | Automated testing                 |

## Installation

The development environment uses Python 3.13.2 on Windows.

```bash
git clone https://github.com/gihankesar/PalmVector.git
cd PalmVector
python -m venv .venv
```

Activate the virtual environment using Windows CMD.

```cmd
.venv\Scripts\activate
python -m pip install -r requirements.txt
```

## Development Roadmap

- [x] Project architecture and environment setup
- [ ] Webcam integration
- [ ] Hand landmark detection
- [ ] Geometric feature extraction
- [ ] Dataset preparation
- [ ] Machine learning classification
- [ ] Real-time inference
- [ ] Graphical user interface
- [ ] Performance evaluation
- [ ] Technical documentation

## Evaluation

The system will be evaluated using:

- Recognition accuracy
- Precision, recall and F1-score
- Confusion matrices
- Inference latency
- Real-time processing speed
- Generalization to unseen participants
- Robustness under environmental variations

## Future Development

PalmVector aims to establish a foundation for future
sign-language recognition and communication-support
applications.
