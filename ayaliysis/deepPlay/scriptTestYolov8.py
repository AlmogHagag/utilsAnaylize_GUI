import cv2
from ultralytics import YOLO

root = 'C:/Users/850503/Documents/Almog/navigation/magicBox/test set-MB1/Navigation and pixel/Nav and Pixel test set 11.10.2017 1.2/cam0/data/'
root = 'C:/Users/850503/Documents/Almog/navigation/navIAI/ayaliysis/'

rootweight = 'C:/Users/850503/Documents/Almog/navigation/navIAI/ayaliysis/train/'
# Load a pretrained YOLOv8n model
model = YOLO(rootweight + 'yolov8n.pt')

# Read an image using OpenCV
source = cv2.imread(root + '/car.jpg') #00219.jpg')
# scale = 6.4
# source = cv2.resize(source, (int(source.shape[1]/scale), int(source.shape[0]/scale)))
# Run inference on the source
results = model(source)  # list of Results objects

# Process results list
for result in results:
    boxes = result.boxes  # Boxes object for bounding box outputs
    masks = result.masks  # Masks object for segmentation masks outputs
    keypoints = result.keypoints  # Keypoints object for pose outputs
    probs = result.probs  # Probs object for classification outputs
    obb = result.obb  # Oriented boxes object for OBB outputs
    masks.show()
    result.show()  # display to screen 
    result.save(filename='result.jpg')  # save to disk
    
    
