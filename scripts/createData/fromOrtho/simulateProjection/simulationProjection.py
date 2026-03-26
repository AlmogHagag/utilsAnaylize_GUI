import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import math
import cv2 # Import OpenCV for homography calculation

import os
from os import listdir
from os.path import isfile, join

"""
 the script calucate the homography matrix between the camera and the map
 and then warp the image to the map
 
 the script is working with the camera nadir angle and the camera position in the world
 you need to set the path root for the images to warp
  
i still do not fully understand how to estimate the homograpy matrix from the camera nadir angle and the camera position in the world.

how to stretch more the x axis !!! 


"""



def remove_black_border(img):

    gray_img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, thresh_img = cv2.threshold(gray_img, 10, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(thresh_img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if not contours:
        print("No non-black contours found in the image.")
        return None

    largest_contour = max(contours, key=cv2.contourArea)
    x, y, w, h = cv2.boundingRect(largest_contour)
    cropped_img = img[y:y+h, x:x+w]

    return cropped_img


# --- Camera Parameters ---
camera_position_world = np.array([0, 0, 3000]) # Camera position in world coordinates (X, Y, Z)
fov_x_degrees = 40 # Horizontal FOV
fov_y_degrees = 20 # Vertical FOV
# Assuming world frame: +X East, +Y North, +Z Up

# Camera orientation: Tilted by a specified angle from the nadir.
# Nadir vector in world frame is [0, 0, -1].
# We define the tilt as a rotation around the World X-axis.
# A positive nadir angle tilts the camera's optical axis towards the World +Y direction.

nadir_angle_degrees = 45 # Angle between the optical axis and the nadir vector
nadir_angle_radians = np.deg2rad(nadir_angle_degrees)


R = np.array([
    [1, 0, 0],
    [0, np.cos(nadir_angle_radians), -np.sin(nadir_angle_radians)],
    [0, -np.sin(nadir_angle_radians), -np.cos(nadir_angle_radians)]
])

# Field of View (FOV) - Separate for X and Y axes

fov_x_radians = np.deg2rad(fov_x_degrees)
fov_y_radians = np.deg2rad(fov_y_degrees)
half_fov_x_radians = fov_x_radians / 2
half_fov_y_radians = fov_y_radians / 2


framePath = 'C:\\Users\\850503\\Documents\\Almog\\data\\nav\\MLT\\Qaqun\\5\\'
videoFrames = [f for f in listdir(framePath) if isfile(join(framePath, f)) and f[-3:]=='png' or f[-4:]=='jepg' or f[-3:]=='jpg']

image_path1 = framePath + videoFrames[0]
image_path2 = framePath +  videoFrames[1]
img1 = cv2.imread(image_path1) # Load the first image should be the map
img2 = cv2.imread(image_path2)

# Get the dimensions of image 1
height, width, _ = img2.shape

# Sensor size in pixels
sensor_height_px = height
sensor_width_px = width
# --- Calculate where Optical Axis Hits Z=0 ---
# The optical axis starts at the camera position and extends in the direction
# of the camera's +Z axis in world coordinates.
# The camera's +Z axis direction vector in world coordinates is the third column of R_transpose.
R_transpose = R.T
optical_axis_direction_world = R_transpose[:, 2]


if optical_axis_direction_world[2] == 0:
     print("Optical axis is parallel to Z=0 plane. It will not hit the ground.")
     point_on_ground_optical_axis = None # Optical axis doesn't hit the ground
     alpha_at_ground = np.inf
else:
    alpha_at_ground = -camera_position_world[2] / optical_axis_direction_world[2]
    point_on_ground_optical_axis = camera_position_world + alpha_at_ground * optical_axis_direction_world


print("Camera Position (World):", camera_position_world)
print("Nadir Angle:", nadir_angle_degrees, "degrees")
print("Optical Axis Direction (World):", optical_axis_direction_world)
if point_on_ground_optical_axis is not None:
    print("Point where Optical Axis hits Z=0 (World):", point_on_ground_optical_axis)
else:
    print("Optical Axis does not hit the Z=0 plane.")


image_plane_corners_cam = np.array([
    [np.tan(half_fov_x_radians), np.tan(half_fov_y_radians), 1],    # Corresponds to Bottom-Right of sensor
    [np.tan(half_fov_x_radians), -np.tan(half_fov_y_radians), 1],   # Corresponds to Top-Right of sensor
    [-np.tan(half_fov_x_radians), -np.tan(half_fov_y_radians), 1],  # Corresponds to Top-Left of sensor
    [-np.tan(half_fov_x_radians), np.tan(half_fov_y_radians), 1]   # Corresponds to Bottom-Left of sensor
])

# Calculate the corresponding points on the ground (Z=0) for each corner ray
points_on_ground_frustum = []

print("\nCalculating Frustum Corner Points on Z=0:")
for i in range(image_plane_corners_cam.shape[0]):
    p_c = image_plane_corners_cam[i, :] # Point on image plane in camera coords

    # Ray direction in world coordinates: V = R_transpose * p_c
    V = R_transpose @ p_c

    # Calculate alpha where the ray hits Z=0: alpha = -C_w,z / V_z
    # C_w,z is camera_position_world[2]
    V_z = V[2]

    if V_z >= 0: # Ray is parallel or pointing upwards
        print(f"  Ray {i+1} is parallel to or pointing above Z=0 plane. It will not hit the ground.")
        point_on_ground = None
    else: # Ray is pointing downwards
        alpha = -camera_position_world[2] / V_z
        # Point on ground: P_w = alpha * V + C_w
        point_on_ground = alpha * V + camera_position_world
        print(f"  Ray {i+1} hits ground at:", point_on_ground)

    points_on_ground_frustum.append(point_on_ground)

# Filter out rays that didn't hit the ground
valid_points_on_ground_frustum = [p for p in points_on_ground_frustum if p is not None]

if not valid_points_on_ground_frustum:
    print("\nNone of the frustum corner rays hit the Z=0 plane. Cannot calculate homography.")
    homography_matrix = None
else:
    print(f"\n{len(valid_points_on_ground_frustum)} frustum corner rays hit the Z=0 plane.")
    if len(valid_points_on_ground_frustum) < 4:
         print("Warning: Less than 4 frustum corners hit the ground. Cannot calculate homography from 4 points.")
         homography_matrix = None
    else:
        # --- Define corresponding points on the sensor (pixel coordinates) ---
        # These points correspond to the order of points_on_ground_frustum: BR, TR, TL, BL
        sensor_corner_points_px = np.array([
            [sensor_width_px, sensor_height_px], # Bottom-Right
            [sensor_width_px, 0],              # Top-Right
            [0, 0],                            # Top-Left
            [0, sensor_height_px]              # Bottom-Left
        ], dtype=np.float32)
        
        # --- Calculate the Homography Matrix ---
        # We need to map points from the ground plane (src) to the sensor plane (dst)
        # The ground points are 3D, but since they are on Z=0, we only need their X, Y coordinates.
        dst_pts = np.array([[p[0], p[1]] for p in valid_points_on_ground_frustum], dtype=np.float32).reshape(-1, 1, 2)
        src_pts = sensor_corner_points_px.reshape(-1, 1, 2)
        dst_pts[:,:,0] = dst_pts[:,:,0] - dst_pts[:,:,0].min()
        dst_pts[:,:,1] = dst_pts[:,:,1] - dst_pts[:,:,1].min()
        # homography_matrix, mask = cv2.findHomography(dst_pts, src_pts, cv2.RANSAC, 5.0)
        homography_matrix, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)
        homography_matrix[0,2]=0
        homography_matrix[1,2]=0
        if homography_matrix is None:
             print("Error: cv2.findHomography failed to calculate the matrix.")
        else:
            print("\nCalculated Homography Matrix (Ground to Sensor):")
            # Use numpy print options to avoid scientific notation for better readability
            np.set_printoptions(suppress=True, precision=6)
            print(homography_matrix)
            # Reset print options if needed elsewhere
            np.set_printoptions(suppress=False, precision=8)


# --- Plotting ---
fig = plt.figure(figsize=(12, 10))
ax = fig.add_subplot(111, projection='3d')

# Plot camera position
ax.scatter(camera_position_world[0], camera_position_world[1], camera_position_world[2], color='r', marker='o', s=100, label='Camera Position')

# Plot optical axis ray if it hits the ground
if point_on_ground_optical_axis is not None:
    ax.plot([camera_position_world[0], point_on_ground_optical_axis[0]],
            [camera_position_world[1], point_on_ground_optical_axis[1]],
            [camera_position_world[2], point_on_ground_optical_axis[2]],
            'r--', label='Optical Axis Ray')

# Plot frustum base on Z=0 if points are valid
if len(valid_points_on_ground_frustum) >= 3: # Need at least 3 points to form a polygon
    # Connect the valid points in order and close the loop
    frustum_base_x = [p[0] for p in valid_points_on_ground_frustum]
    frustum_base_y = [p[1] for p in valid_points_on_ground_frustum]
    frustum_base_z = [p[2] for p in valid_points_on_ground_frustum] # Should all be 0

    # Close the loop for plotting
    frustum_base_x.append(frustum_base_x[0])
    frustum_base_y.append(frustum_base_y[0])
    frustum_base_z.append(frustum_base_z[0])

    ax.plot(frustum_base_x, frustum_base_y, frustum_base_z, 'b-', label='Frustum Base (Z=0)')

    # Plot lines from camera to frustum corners on Z=0
    for p in valid_points_on_ground_frustum:
        ax.plot([camera_position_world[0], p[0]],
                [camera_position_world[1], p[1]],
                [camera_position_world[2], p[2]],
                'b--') # Dashed blue lines

# Plot the Z=0 plane (optional visualization)
# Determine plot limits based on camera position and frustum points
all_x = [camera_position_world[0]] + [p[0] for p in valid_points_on_ground_frustum if p is not None]
all_y = [camera_position_world[1]] + [p[1] for p in valid_points_on_ground_frustum if p is not None]
all_z = [camera_position_world[2]] + [p[2] for p in valid_points_on_ground_frustum if p is not None]

if all_x and all_y and all_z: # Check if lists are not empty
    # Use a small offset for min/max to handle cases where all points have the same coordinate
    min_x, max_x = (min(all_x) - 1, max(all_x) + 1) if len(set(all_x)) > 1 else (all_x[0] - 10, all_x[0] + 10)
    min_y, max_y = (min(all_y) - 1, max(all_y) + 1) if len(set(all_y)) > 1 else (all_y[0] - 10, all_y[0] + 10)
    min_z, max_z = (min(all_z) - 1, max(all_z) + 1) if len(set(all_z)) > 1 else (all_z[0] - 10, all_z[0] + 10)

    plot_limit_x = max(abs(min_x), abs(max_x))
    plot_limit_y = max(abs(min_y), abs(max_y))
    plot_limit = max(plot_limit_x, plot_limit_y, camera_position_world[2]) + 10 # Add some margin


    x_plane = np.linspace(-plot_limit, plot_limit, 10)
    y_plane = np.linspace(-plot_limit, plot_limit, 10)
    X_plane, Y_plane = np.meshgrid(x_plane, y_plane)
    Z_plane = np.zeros_like(X_plane)
    ax.plot_surface(X_plane, Y_plane, Z_plane, color='g', alpha=0.2, label='Z=0 Plane')

    # Set plot limits
    ax.set_xlim([-plot_limit, plot_limit])
    ax.set_ylim([-plot_limit, plot_limit])
    ax.set_zlim([0, camera_position_world[2] + 20]) # Z starts from 0 up to camera height + margin
else:
     # Default limits if no points hit the ground
    ax.set_xlim([-300, 300])
    ax.set_ylim([-300, 300])
    ax.set_zlim([0, camera_position_world[2] + 20])


ax.set_xlabel('X World')
ax.set_ylabel('Y World')
ax.set_zlabel('Z World (Up)')
ax.set_title(f'Camera Position, Optical Axis (Tilt={nadir_angle_degrees}deg), Frustum on Z=0 (FOV_x={fov_x_degrees}deg, FOV_y={fov_y_degrees}deg)')
ax.legend()

# Set aspect ratio to be equal
ax.set_box_aspect([1,1,1])

plt.show()



framePath = 'C:\\Users\\850503\\Documents\\Almog\\data\\nav\\MLT\\Qaqun\\5\\'
videoFrames = [f for f in listdir(framePath) if isfile(join(framePath, f)) and f[-3:]=='png' or f[-4:]=='jepg' or f[-3:]=='jpg']

image_path1 = framePath + videoFrames[0]
image_path2 = framePath +  videoFrames[1]

img1 = cv2.imread(image_path1) # Load the first image should be the map
img2 = cv2.imread(image_path2)

# Get the dimensions of image 1
height, width, _ = img1.shape

# Apply the homography to warp image 2
# The output image will have the same size as image 1
img2_warped = cv2.warpPerspective(img2, (homography_matrix), (width*10, height*10))
img2_warped =  remove_black_border(img2_warped)
# --- Display Results ---
print("\nDisplaying original images and warped image.")
print("Press any key in the image windows to close them.")

# Display original images (optional, they were shown during point selection)
# cv2.imshow('Original Image 1', img1)
# cv2.imshow('Original Image 2', img2)
img2_warped = cv2.resize(img2_warped, (width, height))

# Display the warped image
cv2.imshow('Warped Image 2 onto Image 1', remove_black_border(img2_warped) )

cv2.waitKey(0) # Wait indefinitely until a key is pressed
cv2.destroyAllWindows() # Close all OpenCV windows

cv2.imwrite(framePath + '/sim.png',img2_warped)

