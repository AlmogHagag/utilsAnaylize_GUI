import cv2
import numpy as np
import sys
import os
from os import listdir
from os.path import isfile, join
import matplotlib.pyplot as plt
np.set_printoptions(precision=4, suppress=True)
# Global variables to store points and image copies for drawing
points1 = []
points2 = []
img1_display = None
img2_display = None
current_image = 1 # 1 for img1, 2 for img2
# framePath = 'C:\\Users\\850503\\Documents\\Almog\\data\\nav\\MLT\\\ARIG_DEMO_260225_00022_20250226093115\\4\\'
# videoFrames = [f for f in listdir(framePath) if isfile(join(framePath, f)) and f[-3:]=='png' or f[-4:]=='jepg' or f[-3:]=='jpg']

window_name1 = 'Image 1: Select 4 points'
window_name2 = 'Image 2: Select 4 points'

def mouse_callback(event, x, y, flags, param):
    """
    Mouse callback function to capture clicks and store points.
    Draws a circle on the clicked location for visual feedback.
    """
    global points1, points2, img1_display, img2_display, current_image

    if event == cv2.EVENT_LBUTTONDOWN:
        if current_image == 1:
            if len(points1) < 4:
                points1.append((x, y))
                # Draw a circle on the image copy
                cv2.circle(img1_display, (x, y), 5, (0, 255, 0), -1)
                print(f'Image 1: Selected point {len(points1)}: ({x}, {y})')
                # Update the display window
                cv2.imshow(window_name1, img1_display)
                if len(points1) == 4:
                    print("4 points selected for Image 1. Press any key to proceed to Image 2.")

        elif current_image == 2:
            if len(points2) < 4:
                points2.append((x, y))
                # Draw a circle on the image copy
                cv2.circle(img2_display, (x, y), 5, (0, 255, 0), -1)
                print(f'Image 2: Selected point {len(points2)}: ({x}, {y})')
                # Update the display window
                cv2.imshow(window_name2, img2_display)
                if len(points2) == 4:
                    print("4 points selected for Image 2. Press any key to calculate homography.")


def select_points(image, window_name, num_points=4):
    """
    Displays an image and allows the user to select points using the mouse callback.
    Waits until the required number of points are selected.
    """
    global current_image, img1_display, img2_display

    # Create a copy of the image to draw on
    if window_name == window_name1:
        img1_display = image.copy()
        current_image = 1
    elif window_name == window_name2:
        img2_display = image.copy()
        current_image = 2

    cv2.namedWindow(window_name)
    cv2.setMouseCallback(window_name, mouse_callback)

    print(f"Please click on {num_points} points in '{window_name}'")

    # Display the image and wait for user input
    if window_name == window_name1:
        cv2.imshow(window_name, img1_display)
    elif window_name == window_name2:
        cv2.imshow(window_name, img2_display)

    # Wait until 4 points are selected for the current image
    while True:
        cv2.waitKey(1) # Keep the window open and responsive
        if current_image == 1 and len(points1) == num_points:
            cv2.waitKey(0) # Wait for a key press to move on
            break
        elif current_image == 2 and len(points2) == num_points:
             cv2.waitKey(0) # Wait for a key press to move on
             break

    cv2.destroyWindow(window_name)




def decomposeProjectionMatrix(H, K):
    
    K_inv = np.linalg.inv(K)  # Inverse of the intrinsic matrix
    # Calculate H_prime = K_inv * H
    H_prime = K_inv @ H

    print("H_prime (K_inv * H):")
    print(H_prime)
    print("-" * 30)

    # Extract the columns of H_prime
    h1_prime = H_prime[:, 0]
    h2_prime = H_prime[:, 1]
    h3_prime = H_prime[:, 2]

    # The columns of H_prime are proportional to r1, r2, and t
    # H_prime = lambda * [r1 r2 t]
    # The scale factor lambda can be estimated from the norms of h1_prime and h2_prime
    # since ||r1|| = ||r2|| = 1
    lambda_val = (np.linalg.norm(h1_prime) + np.linalg.norm(h2_prime)) / 2.0

    # Calculate r1, r2, and t by dividing by the scale factor
    r1 = h1_prime / lambda_val
    r1 = r1 / np.linalg.norm(r1)  # Normalize r1
    r2 = h2_prime / lambda_val
    r2 = r2 / np.linalg.norm(r2)  # Normalize r1
    t = h3_prime / lambda_val
    
    return np.array([r1, r2, np.cross(r1, r2)], np.float32), t


def rotationMatrixToEulerXYZ(R):
    """
    Extract pitch (X), yaw (Y), roll (Z) from a rotation matrix using XYZ order.
    Returns angles in radians.
    """
    if abs(R[0, 2]) < 1.0:
        pitch = np.arcsin(-R[0, 2])
        yaw = np.arctan2(R[0, 1], R[0, 0])
        roll = np.arctan2(R[1, 2], R[2, 2])
    else:
        # Gimbal lock case
        pitch = np.pi/2 if R[0, 2] <= -1 else -np.pi/2
        yaw = 0
        roll = np.arctan2(-R[1, 0], R[1, 1])
    


    print("Pitch (X):", np.degrees(pitch))
    print("Yaw (Y):", np.degrees(yaw))
    print("Roll (Z):", np.degrees(roll))



    return pitch, yaw, roll  # X, Y, Z


def decomposeHomographyMat_opencv(H, K):
    
    retval, rotations, translations, normals = cv2.decomposeHomographyMat(H, K)
    target_normal = np.array([0, 0, 1])

    # Find best match
    best_idx = -1
    best_score = -np.inf

    for i, normal in enumerate(normals):
        # Normalize (just in case)
        normal = normal.flatten()
        normal = normal / np.linalg.norm(normal)
        
        # Compute dot product with target
        score = np.abs(np.dot(normal, target_normal))
        
        print(f"Solution {i}: normal={normal}, score={score:.4f}")
        
        if score > best_score:
            best_score = score
            best_idx = i

    print(f"\n Best solution: {best_idx} (score={best_score:.4f})")
    
    rotations = rotations[best_idx]
    translations = translations[best_idx]
    normals = normals[best_idx]
    print("Rotations:")
    print(rotations)
    print("Translations:")
    print(translations)
    
    H_pure = (K @ (rotations + translations @ normals.T)) @ np.linalg.inv(K)
    return rotations, translations, normals, H_pure
    

def main():
    """
    Main function to load images, get points, calculate homography, and warp image.
    """
    # --- Load Images ---
    # if len(sys.argv) != 3:
    #     print("Usage: python your_script_name.py <image1_path> <image2_path>")
    #     return
    framePath = 'C:\\Users\\850503\\Documents\\Almog\\data\\nav\\MLT\\Qaqun\\3\\'
    framePath = 'C:\\Users\\850503\\OneDrive - Israel Aerospace Industries\\Documents\\Almog\\data\\deepSegmntation\\navSeg\\cyberbee\\trySeg\\match\\'

    videoFrames = [f for f in listdir(framePath) if isfile(join(framePath, f)) and f[-3:]=='png' or f[-4:]=='jepg' or f[-3:]=='jpg']

    image_path1 = framePath + videoFrames[0]
    image_path2 = framePath +  videoFrames[1]

    img1 = cv2.imread(image_path1) # Load the first image should be the map
    img2 = cv2.imread(image_path2)

    if img1 is None:
        print(f"Error: Could not load image from {image_path1}")
        return
    if img2 is None:
        print(f"Error: Could not load image from {image_path2}")
        return

    # --- Select Points ---
    select_points(img1, window_name1)
    select_points(img2, window_name2)

    # --- Check if 4 points were selected for both images ---
    if len(points1) != 4 or len(points2) != 4:
        print("Error: Exactly 4 points must be selected on each image.")
        return

    # --- Calculate Homography ---
    # Convert points to numpy arrays of shape (N, 1, 2) or (N, 2)
    # cv2.findHomography expects points in a specific format
    src_pts = np.float32(points2).reshape(-1, 1, 2) # Points from image2 (source)
    dst_pts = np.float32(points1).reshape(-1, 1, 2) # Points from image1 (destination)

    # Find the homography matrix
    # M is the homography matrix, mask indicates which points were used
    H, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)

    if H is None:
        print("Error: Could not calculate homography. Check if points are collinear or insufficient.")
        return

    print("\nHomography Matrix (H):")
    print(H)
    np.savetxt(  framePath +   'projec.txt', H, fmt='%.6f')
    K = np.array([   [1, 0, img2.shape[1]/2], [0, 1, img2.shape[0]/2], [0, 0, 1]   ]) # Example intrinsic matrix (identity for simplicity)
    rotMatrix, transVect = decomposeProjectionMatrix(H, K)
    rotations, translations, normals, H_pure = decomposeHomographyMat_opencv(H, K)

    
    H_pure = (K @ (rotations + translations @ normals.T)) @ np.linalg.inv(K)
    rotationMatrixToEulerXYZ(rotMatrix)
    # --- Warp Image 2 to Image 1's perspective ---
    # Get the dimensions of image 1
    height, width, _ = img1.shape

    # Apply the homography to warp image 2
    # The output image will have the same size as image 1
    img2_warped = cv2.warpPerspective(img2, H, (width, height))

    img2_warped_H_pure = cv2.warpPerspective(img2, H_pure, (width, height))

    # --- Display Results ---
    print("\nDisplaying original images and warped image.")
    print("Press any key in the image windows to close them.")

    # Display original images (optional, they were shown during point selection)
    # cv2.imshow('Original Image 1', img1)
    # cv2.imshow('Original Image 2', img2)

    # Display the warped image
    cv2.imshow('Warped Image 2 onto Image 1', img2_warped)

    cv2.waitKey(0) # Wait indefinitely until a key is pressed
    cv2.destroyAllWindows() # Close all OpenCV windows

    
    cv2.imshow('img2_warped_H_pure', img2_warped_H_pure)

    cv2.waitKey(0) # Wait indefinitely until a key is pressed
    cv2.destroyAllWindows() # Close all OpenCV windows
    
        # --- Save the warped image ---
    output_filename = framePath + 'warped_image.jpg'
    cv2.imwrite(output_filename, img2_warped)
    print(f"\nWarped image saved as '{output_filename}'")
    
if __name__ == "__main__":
    main()
