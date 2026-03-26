from os import listdir
from os.path import isfile, join
import cv2





framePath = 'C:/Users/850503/Documents/Almog/navigation/magicBox/test set-MB1/Navigation and pixel/Nav and Pixel test set 11.10.2017 1.2/cam0/data/'  # frames
framePathWrite = 'C:/Users/850503/Documents/Almog/navigation/magicBox/test set-MB1/Navigation and pixel/Nav and Pixel test set 11.10.2017 1.2/cam0/2/'  # frames

videoFrames = [f for f in listdir(framePath) if isfile(join(framePath, f))]

for nameFile in videoFrames:
    I = cv2.imread(framePath + nameFile)
    I = cv2.resize(I,  (int(I.shape[1]/4),int(I.shape[0]/4)))
    cv2.imwrite(framePathWrite + nameFile[:-3] + 'png', I)
    
    
    


import os
import cv2

# Input and output folder paths
input_folder = 'C:/Users/850503/OneDrive - Israel Aerospace Industries/data/thermal_2025-02-20-10-31-52-126322375_479/thermal_2025-02-20-10-31-52-126322375_479/frames/'
output_folder = 'C:/Users/850503/OneDrive - Israel Aerospace Industries/data/thermal_2025-02-20-10-31-52-126322375_479/thermal_2025-02-20-10-31-52-126322375_479/rotated/'

# Create the output folder if it doesn't exist
os.makedirs(output_folder, exist_ok=True)

# Get a list of all image files in the input folder
image_files = [f for f in os.listdir(input_folder) if os.path.isfile(os.path.join(input_folder, f))]

# Process each image
for image_file in image_files:
    # Read the image
    image_path = os.path.join(input_folder, image_file)
    image = cv2.imread(image_path)

    # Rotate the image by 180 degrees
    rotated_image = cv2.rotate(image, cv2.ROTATE_180)

    # Save the rotated image to the output folder
    output_path = os.path.join(output_folder, image_file)
    cv2.imwrite(output_path, rotated_image)

print("All images have been rotated and saved to the new folder.")