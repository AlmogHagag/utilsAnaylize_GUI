import os
import shutil
from pathlib import Path

# Define paths
root = r"C:\Users\Almog\OneDrive - Israel Aerospace Industries\Documents\Almog\data\asdod\1"
destination = r"C:\Users\Almog\OneDrive - Israel Aerospace Industries\Documents\Almog\data\asdod\frames"

# Create destination folder if it doesn't exist
Path(destination).mkdir(parents=True, exist_ok=True)

# Counter for copied files
copied_count = 0

# Iterate over all folders in root
root_path = Path(root)
if not root_path.exists():
    print(f"Error: Root path does not exist: {root}")
    exit(1)

for folder in root_path.iterdir():
    # Check if it's a directory and starts with 'f_'
    if folder.is_dir() and folder.name.startswith('f_'):
        print(f"Processing folder: {folder.name}")
        
        # Find all files matching fram*.png
        for file in folder.glob('fram*.png'):
            # Copy file to destination
            dest_file = Path(destination) / file.name[5:]
            
            # Handle filename conflicts by adding folder name
            if dest_file.exists():
                # Add folder name to make it unique
                dest_file = Path(destination) / f"{folder.name}_{file.name}"
            
            shutil.copy2(file, dest_file)
            print(f"  Copied: {file.name} -> {dest_file.name}")
            copied_count += 1

print(f"\nTotal files copied: {copied_count}")
