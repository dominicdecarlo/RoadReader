# RoadReader: AI Self-Driving Assistant

A real-time computer vision system for self-driving car assistance using OpenCV and YOLOv8.

## Features

- **Object Detection**: Detects cars, pedestrians, traffic lights, etc. using YOLOv8.
- **Lane Detection**: Identifies lane lines and driving path using Computer Vision.
- **Threat Assessment**: Warns about collision risks, pedestrians, and lane drifting.
- **HUD Overlay**: Displays real-time diagnostics, steering suggestions, and warnings.

## Installation

1. **Install Python 3.8+**
2. **Install Dependencies**:

    ```bash
    pip install -r requirements.txt
    ```

    *Note: This will install `opencv-python`, `ultralytics`, and `numpy`.*

## Usage

1. **Run with Webcam (Default)**:

    ```bash
    python main.py
    ```

2. **Run with Video File**:

    ```bash
    python main.py --input videos\train\00cf8e3d-773de15e.mov
    ```

    - The processed video will be saved as `path/to/video_processed.mp4` in the current directory by default.

3. **Specify Output Directory**:

To train the model on the Kaggle driving dataset:

1. Run `python train.py`.
    - This will automatically download the dataset and start training.
    - Ensure you have a GPU enabled for faster training.
