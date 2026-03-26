import os
import shutil
import cv2
import numpy as np

def copy_every_x_frames(src_folder, dst_folder, x=100):
    # Create destination folder if it doesn't exist
    os.makedirs(dst_folder, exist_ok=True)

    # Get all image files (common extensions)
    image_extensions = ('.png', '.jpg', '.jpeg', '.bmp', '.gif', '.tiff')
    image_files = [f for f in os.listdir(src_folder)
                   if f.lower().endswith(image_extensions) and os.path.isfile(os.path.join(src_folder, f))]

    # Sort files for consistent ordering
    image_files.sort()

    # Copy every x-th image
    for idx, filename in enumerate(image_files):
        if idx % x == 0:
            src_path = os.path.join(src_folder, filename)
            dst_path = os.path.join(dst_folder, filename)
            shutil.copy2(src_path, dst_path)
            print(f"Copied: {filename}")


def get_points_from_user(image):
    points = []

    def click_event(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            points.append((x, y))
            cv2.circle(image, (x, y), 5, (0, 255, 0), -1)
            cv2.imshow("Select 2 Points", image)

    clone = image.copy()
    cv2.imshow("Select 2 Points", clone)
    cv2.setMouseCallback("Select 2 Points", click_event)

    while len(points) < 2:
        cv2.waitKey(1)
    cv2.destroyAllWindows()
    return points

def slice_image_to_patches(image_path, patch_size=(600, 600)):
    image = cv2.imread(image_path)
    # Resize image for display
    screen_res = 1200, 800  # You can adjust this as needed
    h, w = image.shape[:2]
    scale_w = screen_res[0] / w
    scale_h = screen_res[1] / h
    scale = min(scale_w, scale_h, 1.0)  # Don't upscale if image is smaller than screen
    resized_image = cv2.resize(image, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)

    # Get points from user on resized image
    points = get_points_from_user(resized_image.copy())
    # Map points back to original image coordinates
    points = [(int(x / scale), int(y / scale)) for (x, y) in points]
    if image is None:
        print(f"Failed to load image: {image_path}")
        return []

    # points = get_points_from_user(image.copy())
    (x1, y1), (x2, y2) = points
    x_min, x_max = sorted([x1, x2])
    y_min, y_max = sorted([y1, y2])

    roi = image[y_min:y_max, x_min:x_max]
    patches = []
    h, w = roi.shape[:2]
    patch_h, patch_w = patch_size

    for y in range(0, h - patch_h + 1, patch_h):
        for x in range(0, w - patch_w + 1, patch_w):
            patch = roi[y:y+patch_h, x:x+patch_w]
            if patch.shape[0] == patch_h and patch.shape[1] == patch_w:
                patches.append(patch)
    print(f"Extracted {len(patches)} patches of size {patch_size} from ROI.")
    return patches


if __name__ == "__main__":
    
    src_folder = 'C:\\Users\\850503\\OneDrive - Israel Aerospace Industries\\Documents\\Almog\\data\\nav\\slam\\thermal_2025-02-20-10-31-52-126322375_479_analyzed\\thermal_test_6_356\\allFrames\\frames\\'
    dst_folder = os.path.join(os.path.dirname(src_folder), "forMatrixSeg")
    # copy_every_x_frames(src_folder, dst_folder, x=100)
    # img = cv2.imread(src_folder)

    
    # Example usage:
    # image_path = "C:\\Users\\850503\\OneDrive - Israel Aerospace Industries\\Documents\\Almog\\data\\nav\\slam\\maps\\roshHain\\map.tif"
    image_path =  'C:\\Users\\850503\\OneDrive - Israel Aerospace Industries\\Documents\\Almog\\data\\nav\\maps\\Jer_Ortho_2018_3AY_2AY.tif'
    image_path =  'C:\\Users\\850503\\OneDrive - Israel Aerospace Industries\\Documents\\Almog\\data\\nav\\maps\\North_Ortho_2015_1A_11.tif'
    image_path =  'C:\\Users\\850503\\OneDrive - Israel Aerospace Industries\\Documents\\Almog\\data\\nav\\maps\\North_Ortho 2015\\North_Ortho_2015_1C_11.tif'
    image_path =  'C:\\Users\\850503\\OneDrive - Israel Aerospace Industries\\Documents\\Almog\\data\\nav\\maps\\North_Ortho 2015\\North_Ortho_2015_1D_11.tif'

    save_path = 'C:\\Users\\850503\\OneDrive - Israel Aerospace Industries\\Documents\\Almog\\data\\nav\\maps\\'

    patches = slice_image_to_patches(image_path)
    # Save patches as tif images in mapSegMatrix folder inside dst_folder
    save_folder = os.path.join(save_path, "mapSegMatrix")
    os.makedirs(save_folder, exist_ok=True)
    for i, patch in enumerate(patches):
        patch_path = os.path.join(save_folder, f"patch_{i:03d}.tif")
        cv2.imwrite(patch_path, patch)
    print(f"Saved {len(patches)} patches to {save_folder}")