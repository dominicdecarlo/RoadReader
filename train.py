from ultralytics import YOLO
import train_utils

def train_model():
    # 1. Prepare Data
    dataset_path = train_utils.download_dataset()
    yaml_path = train_utils.prepare_data_yaml(dataset_path)
    
    # 2. Load Model
    model = YOLO('yolov8n.pt')  # load a pretrained model (recommended for training)

    # 3. Train
    print("Starting training...")
    results = model.train(
        data=yaml_path,
        epochs=50,
        imgsz=640,
        batch=16,
        name='roadreader_model'
    )
    
    print("Training complete.")
    print(f"Best model saved at: {results.save_dir}")

if __name__ == "__main__":
    train_model()
