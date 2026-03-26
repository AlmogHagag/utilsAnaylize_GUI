import numpy as np
import cv2
import matplotlib.pyplot as plt
import os
import sys
from mpl_toolkits.mplot3d import Axes3D
from matplotlib import cm
import plotly.graph_objects as go
import plotly.io as pio
pio.renderers.default = 'browser'
import plotly.graph_objects as go
from PIL import Image # For converting image to base64 for Plotly if needed, but go.Surface takes numpy directly
import plotly.subplots as sp

# Extrinsic Parameters (R, C_world)
C_world = np.array([50, 50, -100.0], dtype=np.float32) # Camera at (0,0,-2) in world
print("\nCamera World Position (C_world):\n", C_world)
theta_degrees = 15.0  # Rotation angle in degrees


def create_homography_from_pose(K, R, C_world):
    """
    Creates a homography matrix from the Z=0 world plane to the image plane,
    given camera intrinsic and extrinsic parameters.

    Args:
        K (np.array): 3x3 intrinsic camera matrix.
        R (np.array): 3x3 rotation matrix (World to Camera).
        C_world (np.array): 3x1 vector, camera's position in world coordinates.

    Returns:
        np.array: 3x3 homography matrix H.
    """
    # Ensure C_world is a column vector
    C_world = C_world.reshape((3, 1))

    # Get the first two columns of the rotation matrix R
    r1 = R[:, 0:1] # First column
    r2 = R[:, 1:2] # Second column

    # Calculate the translation component in camera coordinates: -R * C_world
    t_camera = -np.dot(R, C_world)
    tN = np.array([[0,0,t_camera[0,0]],
                   [0,0,t_camera[1,0]],
                   [0,0,t_camera[2,0]]], dtype=np.float32)
    H = np.dot(K,  (tN + R))
    # Construct the homography matrix
    # H = K * [r1 | r2 | t_camera]
    # H = np.dot(K, np.hstack((r1, r2, t_camera)))
    
    return H

# --- Define Camera Parameters ---
# Intrinsic Matrix (K)
sensorFov = 120.0  # Field of view in degrees
image_width = 640*2
image_height = 640*2
focal_length =  400.0 #(image_width/2)/np.tan(np.deg2rad(sensorFov/2))  # pixels
cx = image_width / 2    # Principal point x
cy = image_height / 2   # Principal point y

K = np.array([
    [focal_length, 0, cx],
    [0, focal_length, cy],
    [0, 0, 1]
], dtype=np.float32)

print("Intrinsic Matrix (K):\n", K)



# Rotation Matrix (R)
# Camera tilted 30 degrees around its X-axis (roll)
theta_radians = np.deg2rad(theta_degrees)

R = np.array([
    [1, 0, 0],
    [0, np.cos(theta_radians), -np.sin(theta_radians)],
    [0, np.sin(theta_radians), np.cos(theta_radians)]
], dtype=np.float32)

print(f"\nRotation Matrix (R - {theta_degrees} deg around X-axis):\n", R)

# --- Compute Homography ---
H = create_homography_from_pose(K, R, C_world)
print("\nComputed Homography Matrix (H):\n", H)


# --- Image Warping Section ---

# 1. Create a dummy image (representing the plane at Z=0)
# You can replace 'plane_source_image.png' with your own image.
source_image_path = 'plane_source_image.png'
pathImagesSource = 'C:\\Users\\850503\\OneDrive - Israel Aerospace Industries\\Documents\\Almog\\data\\deepSegmntation\\navSeg\\cyberbee\\trySeg\\'
fileList = [file for file in os.listdir(pathImagesSource) if 'Mask' not in file]
source_image_path = os.path.join(pathImagesSource, 'checkBoard.png')  # Use the first image in the list
source_image_path = os.path.join(pathImagesSource, fileList[4])  # Use the first image in the list

try:
    # Try to load an existing image first
    source_image = cv2.imread(source_image_path)
    # source_image = cv2.resize(source_image, (int(source_image.shape[1]/4), int(source_image.shape[0]/4)))  # Resize to match the grid

    if source_image is None:
        raise FileNotFoundError # If read fails but no exception, manually raise
except (FileNotFoundError, Exception):
    # If not found or error, create a simple chessboard pattern
    print(f"Creating a dummy '{source_image_path}' for demonstration.")
    plane_size_pixels = 400
    source_image = np.zeros((plane_size_pixels, plane_size_pixels, 3), dtype=np.uint8)
    
    # Create a simple chessboard pattern
    for i in range(8):
        for j in range(8):
            if (i + j) % 2 == 0:
                source_image[i*50:(i+1)*50, j*50:(j+1)*50] = [200, 200, 200] # Light gray
            else:
                source_image[i*50:(i+1)*50, j*50:(j+1)*50] = [50, 50, 50]   # Dark gray
    
    # Add a border to the plane image to make the edges visible after transform
    cv2.rectangle(source_image, (0,0), (plane_size_pixels-1, plane_size_pixels-1), (0,0,255), 5)
    cv2.imwrite(source_image_path, source_image)
    print("Dummy image created. Please run the script again.")
    exit()

# Convert to RGB for matplotlib display
source_image_rgb = cv2.cvtColor(source_image, cv2.COLOR_BGR2RGB)
source_h, source_w, _ = source_image.shape

# 2. Define the corners of the source image in its own (local) 2D coordinate system.
# These points correspond to a specific region on the Z=0 plane in world coordinates.
# For simplicity, let's assume the source image (plane_source_image.png)
# corresponds to a square region in the world coordinates.
# E.g., if source_w = 400, source_h = 400, and our world grid is -1.5 to 1.5.
# We need to map these image pixels to world coordinates (X, Y, Z=0)
# This mapping needs to be defined for the `findHomography` function if we
# were using it to *find* H from image features.
# But here, we *have* H, which maps world (X,Y) directly to image (u,v).

# To use warpPerspective, we define the `size` of the output canvas.
# The transformation of a plane will make its boundaries potentially extend
# outside the original image dimensions (640x480).
# We need to find the bounding box of the transformed corners of the *world plane* that the image represents.

# Define the *world coordinates* of the corners of the Z=0 plane region that the source image covers.
# Let's assume the source image spans from X=-0.5 to X=0.5 and Y=-0.5 to Y=0.5 on the Z=0 plane.
# These are just arbitrary world units corresponding to the image content.
# Adjust these based on how large your "plane" is in world units.
world_plane_corners = np.array([
    [-0.5*source_image.shape[0], -0.5*source_image.shape[1], 1], # Bottom-Left (X, Y, Z, 1)
    [ 0.5*source_image.shape[0], -0.5*source_image.shape[1], 1], # Bottom-Right
    [ 0.5*source_image.shape[0],  0.5*source_image.shape[1], 1], # Top-Right
    [-0.5*source_image.shape[0],  0.5*source_image.shape[1], 1]  # Top-Left
], dtype=np.float32).T # Transpose to 4x3 homogeneous world points for dot product

# Project these world plane corners to image coordinates using the homography H
# image_corners_homogeneous = H @ world_plane_corners
image_corners_homogeneous = np.dot(H, world_plane_corners)

# Convert to Cartesian (u,v) image coordinates
projected_corners_u = image_corners_homogeneous[0, :] / image_corners_homogeneous[2, :]
projected_corners_v = image_corners_homogeneous[1, :] / image_corners_homogeneous[2, :]
projected_corners_img = np.vstack((projected_corners_u, projected_corners_v)).T

# Determine the bounding box for the output image
min_u, max_u = np.min(projected_corners_img[:, 0]), np.max(projected_corners_img[:, 0])
min_v, max_v = np.min(projected_corners_img[:, 1]), np.max(projected_corners_img[:, 1])

# Calculate translation needed to make all coordinates non-negative
translation_u = -min_u if min_u < 0 else 0
translation_v = -min_v if min_v < 0 else 0

# Adjust the homography matrix to include this translation
# This ensures the transformed image is entirely visible in the new canvas
translation_matrix = np.array([
    [1, 0, translation_u],
    [0, 1, translation_v],
    [0, 0, 1]
], dtype=np.float32)

H_adjusted = np.dot(translation_matrix, H)

# Calculate the new width and height for the output image
output_width = int(max_u - min_u)
output_height = int(max_v - min_v)

# Add a small padding for better visualization
padding = 1500 # pixels
output_width += 2 * padding
output_height += 2 * padding
translation_matrix_padding = np.array([
    [1, 0, padding],
    [0, 1, padding],
    [0, 0, 1]
], dtype=np.float32)

H_final = np.dot(translation_matrix_padding, H_adjusted)

# 3. Apply the Homography Transformation to the source image
# The output size is critical to prevent clipping
warped_image = cv2.warpPerspective(source_image, H_final, (output_width, output_height))
warped_image_rgb = cv2.cvtColor(warped_image, cv2.COLOR_BGR2RGB)

fig_plotly_imgs = sp.make_subplots(rows=1, cols=2, subplot_titles=['Original Plane Image (Source)', f'Projected Image (Camera Tilt: {theta_degrees}°)'])
fig_plotly_imgs.add_trace( go.Image(z=source_image_rgb), row=1, col=1)
fig_plotly_imgs.add_trace( go.Image(z=warped_image_rgb), row=1, col=2)
fig_plotly_imgs.update_xaxes(showticklabels=False).update_yaxes(showticklabels=False)
fig_plotly_imgs.update_layout(height=500, width=1000, showlegend=False)
fig_plotly_imgs.show()

# --- Plotly 3D Visualization Section ---
# Create a meshgrid for the Z=1 plane for Plotly
# It's important that the range of X, Y here matches the `world_plane_corners`
# used for the source image. If the image is 400x400 pixels and we assume
# it covers from -200 to 200 in world X, Y.
# The number of points for the grid should match the image dimensions for best texture quality.
# Plotly expects the image as surfacecolor, with Y flipped for standard image display
# (bottom-left image pixel is (0,0), but Plotly's surface (0,0) is usually bottom-left)
# The Z-coordinate is 1 for the plane.

# For Plotly, X and Y grid points should match the extent of your plane in world coordinates
# Let's say the plane spans from X_min to X_max and Y_min to Y_max.
plane_world_x_min = -0.5 * source_image.shape[1] # e.g., -200
plane_world_x_max =  0.5 * source_image.shape[1] # e.g., 200
plane_world_y_min = -0.5 * source_image.shape[0] # e.g., -200
plane_world_y_max =  0.5 * source_image.shape[0] # e.g., 200

# Create meshgrid for Plotly's go.Surface
# The number of points should ideally match your image resolution for good texture mapping
X_mesh = np.linspace(plane_world_x_min, plane_world_x_max, source_image.shape[1])
Y_mesh = np.linspace(plane_world_y_min, plane_world_y_max, source_image.shape[0])
X_grid, Y_grid = np.meshgrid(X_mesh, Y_mesh)
Z_grid = np.ones_like(X_grid) # The plane is at Z=0

# Ensure image is RGB and correct orientation for Plotly surfacecolor
# Plotly's surfacecolor maps rows to Y and columns to X, often needs flipping.
# Matplotlib's imshow shows (0,0) at top-left.
# For Plotly surface, (0,0) is often bottom-left. We might need to flip the image vertically.
# img_for_plotly_surface = np.flipud(source_image_rgb) # Flip vertically for correct texture mapping
img_for_plotly_surface = (source_image_rgb) # Flip vertically for correct texture mapping

img_for_plotly_surface_gray = cv2.cvtColor(img_for_plotly_surface, cv2.COLOR_RGB2GRAY)/255.0
fig_plotly = go.Figure()

# 1. Draw the Z=0 plane as a surface and overlay the image
trace_plane = go.Surface(x=X_grid, y=Y_grid, z=Z_grid, surfacecolor=img_for_plotly_surface_gray, # Use the image as texture
    colorscale='gray', cmin=0, cmax=1, # Essential for proper color mapping
    showscale=False,  # Hide color scale bar
    name='Z=0 Plane with Image', opacity=1.0 )
fig_plotly.add_trace(trace_plane)

# 2. Draw the camera position
trace_camera_pos = go.Scatter3d(
    x=[C_world[0]], y=[C_world[1]], z=[C_world[2]], mode='markers', marker=dict(size=10, color='red', symbol='circle'),
    name='Camera Position')
fig_plotly.add_trace(trace_camera_pos)

axis_length = 150 # Scale for visualization in world units

x_axis_end = C_world + axis_length * R[:, 0]
trace_camera_x = go.Scatter3d(
    x=[C_world[0], x_axis_end[0]], y=[C_world[1], x_axis_end[1]], z=[C_world[2], x_axis_end[2]], mode='lines',
    line=dict(color='red', width=5), name='Camera X-axis')
fig_plotly.add_trace(trace_camera_x)

# Camera Y-axis (green)
y_axis_end = C_world + axis_length * R[:, 1]
trace_camera_y = go.Scatter3d(
    x=[C_world[0], y_axis_end[0]], y=[C_world[1], y_axis_end[1]], z=[C_world[2], y_axis_end[2]], mode='lines',
    line=dict(color='green', width=5), name='Camera Y-axis')
fig_plotly.add_trace(trace_camera_y)

# Camera Z-axis (blue - optical axis)
z_axis_end = C_world + axis_length * R[:, 2]
trace_camera_z = go.Scatter3d(
    x=[C_world[0], z_axis_end[0]], y=[C_world[1], z_axis_end[1]], z=[C_world[2], z_axis_end[2]], mode='lines',
    line=dict(color='blue', width=5), name='Camera Z-axis (Optical)')
fig_plotly.add_trace(trace_camera_z)

# 4. Draw the world axes at the origin
world_axis_length = 200 # Adjust size for world axes
# X-axis (red)
fig_plotly.add_trace(go.Scatter3d(
    x=[0, world_axis_length], y=[0, 0], z=[0, 0], mode='lines',
    line=dict(color='red', width=3), name='World X-axis'
))
# Y-axis (green)
fig_plotly.add_trace(go.Scatter3d(
    x=[0, 0], y=[0, world_axis_length], z=[0, 0], mode='lines',
    line=dict(color='green', width=3), name='World Y-axis'
))
# Z-axis (blue)
fig_plotly.add_trace(go.Scatter3d(
    x=[0, 0], y=[0, 0], z=[0, world_axis_length], mode='lines',
    line=dict(color='blue', width=3), name='World Z-axis'
))

# 5. Set plot layout and camera view
fig_plotly.update_layout(
    title=f'3D View: Plane, Camera, and Axes (Camera Tilt: {theta_degrees}°)',
    scene=dict(
        xaxis_title='X (World)', yaxis_title='Y (World)', zaxis_title='Z (World)',
        aspectmode='data', # Ensures equal scaling for x, y, z axes
        # Set initial camera view
        camera=dict(up=dict(x=0, y=1, z=0), # Y-axis points up in the viewer
            center=dict(x=0, y=0, z=0), eye=dict(x=C_world[0]/100.0, y=C_world[1]/100.0, z=C_world[2]/100.0) # Adjust factor for zoom
        )
    ),
    # Add a custom legend to show labels of camera axes
    showlegend=True,
    legend=dict(x=0.0, y=0.95)
)
# fig_plotly.write_html("3d_plot_output.html")
fig_plotly.show()

1
