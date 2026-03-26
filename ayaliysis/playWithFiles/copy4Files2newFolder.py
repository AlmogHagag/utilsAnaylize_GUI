import os
import shutil


root = 'C:/Users/850503/Documents/Almog/data/nav/save/finderDataGoogle/stockCity/'
# Paths
frames_folder = root + "fr"
new_folder = root + "new"

# Create the new folder if it doesn't exist
if not os.path.exists(new_folder):
    os.makedirs(new_folder)

# Get a sorted list of files in the frames folder
files = sorted(os.listdir(frames_folder))
newName = int(files[0][0:-4])
# Filter every 4th file and copy it to the new folder
for i in range(0, len(files), 4):
    file_path = os.path.join(frames_folder, files[i])
    if os.path.isfile(file_path):  # Ensure it's a file
        newName = newName + 1
        shutil.copy(file_path, os.path.join(new_folder, str(newName).zfill(5)+ '.png' ))

print("Every 4th file has been copied to the 'new' folder.")
