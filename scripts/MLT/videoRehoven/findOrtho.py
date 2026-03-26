import os
import numpy as np
from PIL import Image # Pillow library for image manipulation
Image.MAX_IMAGE_PIXELS = None # Set to None for no limit, or a larger integer (e.g., 2000000000 for 2 billion pixels)

import pyproj
from pyproj import Proj
import cv2

def find_tfw_for_location(root_dir: str, location_utm: tuple) -> str | None:
    """
    Finds the .tfw file within a root directory (and its subfolders)
    whose corresponding image covers the given UTM coordinate.
    Args:
        root_dir (str): The root directory to start searching from.
        location_utm (tuple): A tuple (easting, northing) representing the UTM coordinate.
    Returns:
        str or None: The full path to the .tfw file if found, otherwise None.
                     Returns the first match found.
    """
    loc_easting  = location_utm[0]
    loc_northing = location_utm[1]


    # Common image extensions to look for corresponding to the .tfw file
    image_extensions = ('.tif', '.tiff', '.jpg', '.jpeg', '.png')

    # Walk through the directory tree
    for dirpath, dirnames, filenames in os.walk(root_dir):
        for filename in filenames:
            # Check if the current file is a .tfw file
            if filename.lower().endswith('.tfw'):
                tfw_path = os.path.join(dirpath, filename)
                base_name = os.path.splitext(filename)[0] # Get filename without extension
                # print('check tfw file:', tfw_path)
                # Try to find the corresponding image file (e.g., map.tif for map.tfw)
                image_path = None
                for ext in image_extensions:
                    potential_image_path = os.path.join(dirpath, base_name + ext)
                    if os.path.exists(potential_image_path):
                        image_path = potential_image_path
                        break

                if image_path is None:
                    print(f"Warning: No corresponding image found for {tfw_path}. Skipping this .tfw file.")
                    continue

                try:
                    # Read the 6 lines from the .tfw file
                    with open(tfw_path, 'r') as f:
                        lines = [float(line.strip()) for line in f if line.strip()]
                    
                    if len(lines) != 6:
                        print(f"Warning: {tfw_path} does not contain 6 valid lines. Skipping.")
                        continue

                    A, B, C, D, E, F = lines

                    if not np.isclose(B, 0.0) or not np.isclose(C, 0.0):
                        print(f"Warning: {tfw_path} has non-zero rotation/skew (B={B}, C={C}). "
                              "Bounding box check might be inaccurate for rotated images. Skipping for now.")
                        continue
                    
                    with Image.open(image_path) as img:
                        img_width, img_height = img.size
                    
                    
                    # Get image dimensions (width, height) in pixels
                    # img = cv2.imread(image_path)
                    # img_width = img.shape[1] if img is not None else 0
                    # img_height = img.shape[0] if img is not None else 0
                    
                    # Calculate the world coordinates of the image's top-left corner.
                    # TFW parameters (E, F) refer to the *center* of the top-left pixel.
                    x_top_left_corner = E - A / 2.0
                    y_top_left_corner = F - D / 2.0 # D is typically negative, so -D/2 moves it UP in world coords

                    # Calculate the world coordinates of the image's bottom-right corner.
                    x_bottom_right_corner = x_top_left_corner + A * img_width
                    y_bottom_right_corner = y_top_left_corner + D * img_height # D is negative, so D*img_height moves it DOWN

                    # Determine the overall bounding box (min/max X and Y)
                    min_x = min(x_top_left_corner, x_bottom_right_corner)
                    max_x = max(x_top_left_corner, x_bottom_right_corner)
                    min_y = min(y_top_left_corner, y_bottom_right_corner)
                    max_y = max(y_top_left_corner, y_bottom_right_corner)

                    # Check if the given UTM location falls within this bounding box
                    if min_x <= loc_easting <= max_x and min_y <= loc_northing <= max_y:
                        return tfw_path # Return the path of the first matching .tfw file

                except (ValueError, IndexError) as e:
                    print(f"Error reading or parsing {tfw_path}: {e}. Skipping.")
                except FileNotFoundError:
                    # This case should ideally be caught by the image_path check, but good to have.
                    print(f"Error: Image file not found for {tfw_path}. Skipping.")
                except Exception as e:
                    print(f"An unexpected error occurred with {tfw_path}: {e}. Skipping.")

    return None # No matching .tfw file found

# --- Example Usage ---
if __name__ == "__main__":

    root_dir = 'C:/Users/850503/OneDrive - Israel Aerospace Industries/Documents/Almog/data/nav/maps/'
    
    centerFrameGeo = [31.9134727269, 35.0001830026]  # Example center coordinates (latitude, longitude)
    myProj = Proj(proj='utm', zone=36, ellps='WGS84')
    UTMcoordinate = np.array([myProj(centerFrameGeo[1], centerFrameGeo[0])], np.float32).squeeze(0)
    pathOrtho = find_tfw_for_location(root_dir, UTMcoordinate)
    print('');print('');print('')
    print('Check tfw file:', pathOrtho)
    
    
   