from ultralytics import YOLO

rootweight = 'C:/Users/850503/Documents/Almog/navigation/navIAI/ayaliysis/train/'
# Load a pretrained YOLOv8n model
model = YOLO(rootweight + 'yolov8n.pt')

# Load a model
model = YOLO(rootweight + 'yolov8n.yaml')  # build a new model from YAML
model = YOLO(rootweight + 'yolov8n.pt')  # load a pretrained model (recommended for training)
model = YOLO(rootweight +'yolov8n.yaml').load(rootweight + 'yolov8n.pt')  # build from YAML and transfer weights

# Train the model
results = model.train(data='coco8.yaml', epochs=100, imgsz=640)