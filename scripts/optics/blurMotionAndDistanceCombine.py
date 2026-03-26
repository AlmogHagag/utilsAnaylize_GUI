import numpy as np
import cv2
from PIL import Image
import matplotlib.pyplot as plt


import cv2
import numpy as np

def motion_blur_kernel(length, angle):
    """Generate a motion blur kernel (PSF) for a given length and angle."""
    # Create an empty kernel
    kernel = np.zeros((length, length))
    # Calculate center
    center = length // 2
    # Draw a line on the kernel
    cv2.line(kernel, 
             ( int( center - (np.cos(angle) * center)), int(center - (np.sin(angle) * center))),
             (int(center + (np.cos(angle) * center)), int(center + np.sin(angle) * center)),
             1, thickness=1)
    # Normalize
    kernel /= kernel.sum()
    return kernel

def apply_motion_blur(image, velocityVec, exposereTime, orthoResInPixels2meter):
    """
    Apply motion blur to an image given a velocity vector (vx, vy).
    
    Parameters:
        image: np.ndarray - Input image
        velocity_vector: tuple(float, float) - (vx, vy)
        blur_strength: int - Approximate length of blur kernel
        
    Returns:
        Blurred image
    """
    
    blurOnGroundInMeter = np.sum(velocityVec**2)**0.5 * exposereTime 
    blur_strength = blurOnGroundInMeter/ (orthoResInPixels2meter /2)  
        
    vx, vy, vz = velocityVec
    if vx == 0 and vy == 0:
        return image  # No motion, return original
    
    if int(blur_strength) <= 1:
        return image  # No motion, return original
    
    # Calculate angle from velocity
    angle = np.arctan2(vy, vx)
    
    # Create motion blur kernel
    kernel_size = int(blur_strength)
    kernel = motion_blur_kernel(kernel_size, angle)

    # fig, ax = plt.subplots(1, 1, figsize=(10, 5))
    # ax.imshow(kernel, cmap='gray')
    
    # Apply the kernel to the image using filter2D
    if len(image.shape) == 2:
        blurred = cv2.filter2D(image, -1, kernel)
    else:
        blurred = np.zeros_like(image)
        for i in range(3):  # Apply to each channel
            blurred[..., i] = cv2.filter2D(image[..., i], -1, kernel)

    return blurred


def simulate_sensor_capture(img0, imageBase, base_resolution_m_per_pixel, sensor_height_m=1000, fov_deg=30, 
                            sensor_res=(640, 512), motion_blur_pixels=1, motion_angle_deg=0):
    """
    Simulates the effect of sensor resolution and motion blur on a high-res image.
    """

    # 1. Compute GSD from sensor
    fov_rad = np.deg2rad(fov_deg)
    sensor_width_m = 2 * sensor_height_m * np.tan(fov_rad / 2)  # horizontal FOV footprint
    sensor_gsd = sensor_width_m / sensor_res[0]  # meters per pixel in sensor

    print(f"Sensor GSD: {sensor_gsd:.3f} m/pixel")

    # 2. Compute scale factor to match base image GSD to sensor GSD
    scale = base_resolution_m_per_pixel / sensor_gsd
    new_size = (int(imageBase.shape[1] * scale), int(imageBase.shape[0] * scale))

    # 3. Resize to simulate optical resolution limit
    image_resampled = cv2.resize(imageBase, new_size, interpolation=cv2.INTER_AREA)

    # 4. Apply motion blur
    ksize = max(1, int(motion_blur_pixels))
    kernel = np.zeros((ksize, ksize))
    center = ksize // 2

    if motion_angle_deg == 0:
        kernel[center, :] = 1
    elif motion_angle_deg == 90:
        kernel[:, center] = 1
    else:
        angle_rad = np.deg2rad(motion_angle_deg)
        x1 = int(center + np.cos(angle_rad) * center)
        y1 = int(center + np.sin(angle_rad) * center)
        x0 = int(center - np.cos(angle_rad) * center)
        y0 = int(center - np.sin(angle_rad) * center)
        cv2.line(kernel, (x0, y0), (x1, y1), 1.0, thickness=1)

    kernel /= np.sum(kernel)
    blurred = cv2.filter2D(image_resampled, -1, kernel)
    
    
    # plt.figure(figsize=(12, 4))
    # plt.subplot(1, 4, 4)
    # plt.title("Original (High-Res)")
    # plt.imshow(img0)
    # plt.axis('off')
    
    # Plot
    # plt.figure(figsize=(12, 4), num=9)
    # plt.title("Original (High-Res)")
    # plt.imshow(imageBase)
    # plt.axis('off')

    # plt.figure(figsize=(12, 4), num=4)
    # plt.title("Optical Resolution Only")
    # plt.imshow(image_resampled)
    # plt.axis('off')

    # plt.figure(figsize=(12, 4), num=40)
    # plt.title("Final Sensor Output")
    # plt.imshow(blurred)
    # plt.axis('off')

    # plt.tight_layout()
    # plt.show()


    return blurred, image_resampled


if __name__=='__main__':
    
    image = cv2.imread("C:/Users/850503/Documents/Almog/data/nav/dataCreated/frames2005_4000/frames/0000.png")
    
    
    velocityDircetion = np.array([5, 5], np.float32)  # Horizontal and vertical motion
    velocityMagnitude = 200
    velocityVec = velocityMagnitude*velocityDircetion / np.linalg.norm(velocityDircetion)  # Normalize
    exposereTime = 8/1000  # expose time in seconds
    
    orthoResInPixels2meter = 0.5
    
    blurred_img = apply_motion_blur(image, velocityVec, velocityDircetion, velocityMagnitude, exposereTime, orthoResInPixels2meter)

    cv2.imshow("Blurred", blurred_img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()