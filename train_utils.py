import kagglehub
import os
import yaml
import shutil

def download_dataset():
    print("Downloading dataset from Kaggle...")
    path = kagglehub.dataset_download("deeplyft/driving-video-subset-50-with-object-tracking")
    print(f"Dataset downloaded to: {path}")
    return path

def prepare_data_yaml(dataset_path):
    """
    Creates a data.yaml file for YOLOv8 training.
    Assumes the dataset structure is compatible or needs minor adjustment.
    """
    # NOTE: This is a placeholder structure. 
    # Real datasets often need specific folder structures (images/train, labels/train).
    # We will point YOLO to the downloaded path and hope it's in a standard format,
    # or we might need to move files around.
    
    # Let's assume the downloaded dataset has 'train' and 'val' folders.
    # If not, the user might need to manually adjust or we need to inspect the folder first.
    
    data = {
        'path': dataset_path,
        'train': 'train/images',
        'val': 'valid/images',
        'nc': 80, # Default COCO classes, user might need to adjust based on dataset labels
        'names': ['person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus', 'train', 'truck', 'boat', 'traffic light', 'fire hydrant', 'stop sign', 'parking meter', 'bench', 'bird', 'cat', 'dog', 'horse', 'sheep', 'cow', 'elephant', 'bear', 'zebra', 'giraffe', 'backpack', 'umbrella', 'handbag', 'tie', 'suitcase', 'frisbee', 'skis', 'snowboard', 'sports ball', 'kite', 'baseball bat', 'baseball glove', 'skateboard', 'surfboard', 'tennis racket', 'bottle', 'wine glass', 'cup', 'fork', 'knife', 'spoon', 'bowl', 'banana', 'apple', 'sandwich', 'orange', 'broccoli', 'carrot', 'hot dog', 'pizza', 'donut', 'cake', 'chair', 'couch', 'potted plant', 'bed', 'dining table', 'toilet', 'tv', 'laptop', 'mouse', 'remote', 'keyboard', 'cell phone', 'microwave', 'oven', 'toaster', 'sink', 'refrigerator', 'book', 'clock', 'vase', 'scissors', 'teddy bear', 'hair drier', 'toothbrush']
    }
    
    yaml_path = os.path.join(os.getcwd(), 'data.yaml')
    with open(yaml_path, 'w') as f:
        yaml.dump(data, f)
    
    print(f"Created data.yaml at {yaml_path}")
    return yaml_path

if __name__ == "__main__":
    path = download_dataset()
    prepare_data_yaml(path)
