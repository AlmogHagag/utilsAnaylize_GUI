import os



# Define the path to the directory containing the folders
base_path = r'C:\Users\850503\Documents\Almog\data\nav\save\matchSingleParis\finderFail'


base_path = r'C:\Users\Almog\OneDrive - Israel Aerospace Industries\Documents\Almog\data\session_2026-01-04_14-47-20_309\trajectories\trajec0001\frames'
def changeFolderNames(base_path):
    # Get a list of folders in the directory
    folders = [f for f in os.listdir(base_path) if os.path.isdir(os.path.join(base_path, f))]

    # Rename the first 10 folders
    for i, folder in enumerate(folders):
        old_path = os.path.join(base_path, folder)
        new_folder_name = f"{i + 1}"  # Define the new name
        new_path = os.path.join(base_path, new_folder_name)
        
        os.rename(old_path, new_path)
        print(f"Renamed: {old_path} -> {new_path}")

def changeFileNames(base_path):
    # Get a list of folders in the directory
    # folders = [f for f in os.listdir(base_path) if os.path.isdir(os.path.join(base_path, f))]

    # Rename files in each folder
    # for folder in folders:
        folder_path = base_path
        files = [f for f in os.listdir(folder_path) if os.path.isfile(os.path.join(folder_path, f))]
        
        for i, file in enumerate(files):
            old_file_path = os.path.join(folder_path, file)
            new_file_name = file.split('_')[1]  # Define the new name
            new_file_path = os.path.join(folder_path, new_file_name)
            
            os.rename(old_file_path, new_file_path)
            print(f"Renamed: {old_file_path} -> {new_file_path}")

if __name__ == '__main__':
    # changeFolderNames(base_path)
    changeFileNames(base_path)