from ultralytics import SAM
import cv2
import matplotlib.pyplot as plt
from ultralytics import settings
from ultralytics import YOLO
rootweight = 'C:/Users/850503/Documents/Almog/navigation/navIAI/ayaliysis/train/'

# View all settings
print(settings)


# Load a model
# model = SAM('sam_b.pt')
model = YOLO(rootweight + 'yolov8m.pt')

# Display model information (optional)
model.info()


# Read an image using OpenCV
root = 'C:/Users/850503/Documents/Almog/navigation/navIAI/ayaliysis/'
source = cv2.imread(root + '/car.jpg') 

# root = 'C:/Users/850503/Documents/Almog/navigation/datasets/example/'
# source = cv2.imread(root + '/1.jpg') #00219.jpg')

root = 'C:/Users/850503/Documents/Almog/navigation/datasets/example/'
import os
arr = os.listdir(root)
# source = cv2.imread(root + '/2.jpg') #00219.jpg')


# root = 'C:/Users/850503/Documents/Almog/navigation/magicBox/test set-MB1/Navigation and pixel/Nav and Pixel test set 11.10.2017 1.2/cam0/data/'
# source = cv2.imread(root + '/00219.jpg')
# scale = 6.4
# source = cv2.resize(source, (int(source.shape[1]/scale), int(source.shape[0]/scale)))

results = model(source)  # list of Results objects


for result in results:
    result = result.to('cpu')

    boxes = result.boxes  # Boxes object for bounding box outputs
    print("boxes.__doc__:", boxes.__doc__)

    print(result.boxes.data.shape)
    print(boxes.cpu())

    print(result.boxes.data[0,:])
    print('class = ', result.boxes.data[0,5])
    print('how result.show know that 2 is car')

    masks = result.masks  # Masks object for segmentation masks outputs
    
    # https://docs.ultralytics.com/reference/engine/results/#ultralytics.engine.results.BaseTensor.to
    print('YOLOv8 operate Instance Segmentation no semntic one')
    print(result.orig_shape)
    print("boxes.__doc__:", boxes.__doc__)
    print(masks.xy)
    print(masks.cpu().shape)
    print(masks.cpu().numpy().data)
    classNum = 1
    print(masks.cpu().numpy().data[classNum,:,:])
    print(result.orig_shape )
    print(masks.__doc__)
    print(masks.xy[1])
    
    print(result.boxes.data.shape)
    
    
    keypoints = result.keypoints  # Keypoints object for pose outputs
    probs = result.probs  # Probs object for classification outputs
    obb = result.obb  # Oriented boxes object for OBB outputs
    orig_img = result.orig_img
      
    
    classNum = 1
    plt.imshow(masks.cpu().numpy().data[classNum,:,:])
    
    
    plt.imshow(masks.cpu().numpy().data[0,:,:])
    plt.imshow(masks.cpu().numpy().data[2,:,:])
    plt.imshow(masks.cpu().numpy().data[3,:,:])
    plt.imshow(masks.cpu().numpy().data[30,:,:])

    plt.imshow(result.orig_img)
    
    result.show()

