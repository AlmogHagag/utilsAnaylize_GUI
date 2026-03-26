import os
import numpy as np
from PIL import Image

def calculate_mean_std(image_folder):
    # Initialize lists to store the sum and count of pixel values
    mean = np.zeros(3)
    std = np.zeros(3)
    count = 0

    # Iterate over all files in the given folder
    for filename in os.listdir(image_folder):
        # Construct the full file path
        file_path = os.path.join(image_folder, filename)
        
        # Check if the file is an image (you can add more formats as needed)
        if filename.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.gif')):
            # Open the image and convert it to RGB
            with Image.open(file_path).convert('RGB') as img:
                # Convert the image to a numpy array and normalize to [0, 1]
                img_array = np.array(img) / 255.0
                # Update mean and std calculations
                mean += img_array.mean(axis=(0, 1))
                std += img_array.std(axis=(0, 1))
                count += 1

    if count > 0:
        mean /= count
        std /= count
    else:
        raise ValueError(f"No images found in the folder: {image_folder}")

    return mean, std, count

def merge_means_and_stds(folder1, folder2):
    # Calculate mean and std for the first folder
    mean1, std1, n1 = calculate_mean_std(folder1)
    # Calculate mean and std for the second folder
    mean2, std2, n2 = calculate_mean_std(folder2)

    # Calculate merged mean
    merged_mean = (n1 * mean1 + n2 * mean2) / (n1 + n2)

    # Calculate merged standard deviation
    merged_std = np.sqrt(((n1 - 1) * (std1 ** 2) + (n2 - 1) * (std2 ** 2) +
                          n1 * (mean1 - merged_mean) ** 2 +
                          n2 * (mean2 - merged_mean) ** 2) / (n1 + n2 - 1))

    return merged_mean, merged_std

# Example usage:
train_dir_noise = 'C:\\Users\\850503\\Documents\\Almog\\data\\nav\\save\\SAR\\pathEstim\\4almog\\Ramon\\SAR\\frames\\dataClassifer\\noise\\'  # E.g., 'data/train/'
train_dir_good = 'C:\\Users\\850503\\Documents\\Almog\\data\\nav\\save\\SAR\\pathEstim\\4almog\\Ramon\\SAR\\frames\\dataClassifer\\ok\\'  # E.g., 'data/train/'
    
merged_mean, merged_std = merge_means_and_stds(train_dir_noise, train_dir_good)
print(f'Merged Mean: {merged_mean}, Merged Standard Deviation: {merged_std}')
