from ultralytics import YOLO

model = YOLO('yolov8-cls.yaml').load('yolov8n-cls.pt')

if __name__ == '__main__':
    results = model.train(data='herb/',
                epochs=10, imgsz=64)