import cv2
import numpy as np
import os
import sys
import random

def add_random_ellipses_to_image(image_path, num_ellipses=3):
    """
    Reads an image, adds a specified number of random ellipses to it,
    and returns the modified image.

    Args:
        image_path (str): The path to the input image file.
        num_ellipses (int): The number of random ellipses to add.

    Returns:
        numpy.ndarray: The image with added ellipses, or None if the image
                       could not be read.
    """
    # Read the image
    img = cv2.imread(image_path)

    if img is None:
        print(f"Warning: Could not read image from {image_path}. Skipping.")
        return None

    # Get image dimensions
    height, width = img.shape[:2]

    # Add random ellipses
    for _ in range(num_ellipses):
        # Generate random center coordinates within image bounds
        center_x = random.randint(int(width * 0.1), int(width * 0.9)) # Avoid edges
        center_y = random.randint(int(height * 0.1), int(height * 0.9)) # Avoid edges
        center = (center_x, center_y)

        # Generate random major and minor axis lengths (between 50 and 200)
        # Ensure major axis is always greater than or equal to minor axis
        axis1 = random.randint(10, 200)
        axis2 = random.randint(10, 200)
        major_axis = max(axis1, axis2)
        minor_axis = min(axis1, axis2)
        axes = (major_axis, minor_axis)

        # Generate random angle (orientation) in degrees (0 to 360)
        angle = random.randint(0, 360)

        # Generate random color (BGR format)
        color = (random.randint(0, 255), random.randint(0, 255), random.randint(0, 255))
        color = (0,0,0) # Black color
        # Generate random thickness (-1 for filled, or 1 to 5 for outline)
        thickness = random.choice([-1, 1, 2, 3, 4, 5])
        thickness = -1
        # Draw the ellipse on the image
        cv2.ellipse(img, center, axes, angle, 0, 360, color, thickness)

    return img

# --- Main script execution ---
if __name__ == "__main__":
    

    input_folder = 'C:\\Users\\850503\\Documents\\Almog\\data\\nav\\dataCreated\\frames2005\\frames\\'
    output_folder = 'C:\\Users\\850503\\Documents\\Almog\\data\\nav\\dataCreated\\frames2005Clouds\\frames\\'

    # Check if input folder exists
    if not os.path.isdir(input_folder):
        print(f"Error: Input folder '{input_folder}' not found.")
        sys.exit(1)

    # Create output folder if it doesn't exist
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)
        print(f"Created output folder: '{output_folder}'")
    else:
        print(f"Output folder '{output_folder}' already exists.")

    # Supported image extensions (you can add more if needed)
    image_extensions = ('.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff')

    print(f"\nProcessing images in '{input_folder}'...")

    # Iterate through files in the input folder
    processed_count = 0
    for filename in os.listdir(input_folder):
        # Check if the file is an image
        if filename.lower().endswith(image_extensions):
            input_image_path = os.path.join(input_folder, filename)
            output_image_path = os.path.join(output_folder, filename)

            print(f"  Processing '{filename}'...")

            # Add ellipses to the image
            modified_image = add_random_ellipses_to_image(input_image_path)

            # Save the modified image if processing was successful
            if modified_image is not None:
                cv2.imwrite(output_image_path, modified_image)
                print(f"    Saved modified image to '{output_image_path}'")
                processed_count += 1

    print(f"\nFinished processing. Added ellipses to {processed_count} images.")

