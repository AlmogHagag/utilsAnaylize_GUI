import os
import shutil
import numpy as np
import cv2

# Define source and destination folder paths
source_folder = "C:\\Users\\850503\\Documents\\Almog\\data\\nav\\save\\finderDataGoogle\\hafiaFirstSite\\frames"
source_folder = "C:\\Users\\850503\\OneDrive - Israel Aerospace Industries\\Documents\\Almog\\data\\nav\\slam\\thermal_2025-02-20-10-31-52-126322375_479_analyzed\\thermal_test_6_356\\allFrames\\\pickleResultsTrajec\\"

destination_folder = "C:\\Users\\850503\\Documents\\Almog\\data\\nav\\save\\finderDataGoogle\\hafiaFirstSite\\framesSparse"
destination_folder = "C:\\Users\\850503\\OneDrive - Israel Aerospace Industries\\Documents\\Almog\\data\\nav\\slam\\thermal_2025-02-20-10-31-52-126322375_479_analyzed\\thermal_test_6_356\\allFrames\\"

# Create the destination folder if it doesn't exist
os.makedirs(destination_folder, exist_ok=True)

# Get a sorted list of all files in the source folder
files = sorted(os.listdir(source_folder))
files = [ name for name in   os.listdir(source_folder) if name.endswith('.png') or name.endswith('.jpg')]
filesNun = [ int(name.split('cv_')[1].split('.')[0]) for name in   os.listdir(source_folder) if name.endswith('.png') or name.endswith('.jpg')]
filesNun = np.array(filesNun)
filesNunInd = np.argsort(filesNun)
filesSort = [ files[i] for i in filesNunInd]

# Counter for renaming files in the destination folder
counter = 1

# Iterate through the files and copy every 10th file
for i, file_name in enumerate(filesSort):
    if i % 1 == 0:  # Copy every 10th file
        source_path = os.path.join(source_folder, file_name)
        img = cv2.imread(source_path)
        import matplotlib.pyplot as plt
        img = img[2230:7000,:,:]
        # Collect frames for video
        if i == 0:
            height, width, layers = img.shape
            video_path = os.path.join(destination_folder, "output_video.avi")
            fourcc = cv2.VideoWriter_fourcc(*'XVID')
            video_writer = cv2.VideoWriter(video_path, fourcc, 10, (width, height))
        video_writer.write(img)
        if i == len(filesSort) - 1:
            video_writer.release()
        
        # new_file_name = f"{counter:05d}.png"  # Generate new file name (e.g., 00001.png)
        # destination_path = os.path.join(destination_folder, new_file_name)
        # shutil.copy(source_path, destination_path)
        counter += 1
        print(counter)
        
        
video_writer.release()
print(f"Files copied and renamed in {destination_folder}")

