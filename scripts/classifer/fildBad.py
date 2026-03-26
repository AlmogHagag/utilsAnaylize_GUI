import os

import shutil

# Specify the source file and the destination file
source_file = 'path/to/source/file.txt'
destination_file = 'path/to/destination/file.txt'
root = 'C:\\Users\\850503\\Documents\\Almog\\data\\nav\\save\\SAR\\pathEstim\\4almog\\Ramon\\SAR\\frames\\dataClassifer\\'

destination_file = root + 'bad'
# Copy the file
# shutil.copy(source_file, destination_file)

def find_unique_files(folder1, folder2):
    # Get a set of filenames in each folder
    files_in_folder1 = set(os.listdir(folder1))
    files_in_folder2 = set(os.listdir(folder2))
    
    # Find files that are in folder1 but not in folder2
    unique_files = files_in_folder1 - files_in_folder2
    
    # Output the unique files
    if unique_files:
        print("Files in folder1 but not in folder2:")
        for file in unique_files:
            # Copy the file
            shutil.copy(root + '..\\8m\\' + file, destination_file)
    else:
        print("No unique files in folder1.")
        
# Usage example
folder2 = root + 'ok'
folder1 = root + '..\\8m'
find_unique_files(folder1, folder2)
