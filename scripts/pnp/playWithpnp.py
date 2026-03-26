import cv2
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # Import for 3D plotting

def create_map_and_camera_projection():
    """
    Creates a simulated map, camera, and projects map points to the image plane,
    including a camera pitch.

    Returns:
        image_points: 2D numpy array of image point coordinates.
        map_points: 3D numpy array of map point coordinates.
        camera_matrix: 3x3 numpy array representing the camera matrix.
        R: 3x3 rotation matrix.
        t: 3x1 translation vector.
    """
    # 1. Define the Map (on Z=0 plane)
    map_width = 100  # Units: meters
    map_height = 100 # Units: meters
    num_points_x = 5  # Number of points along X-axis
    num_points_y = 5  # Number of points along Y-axis

    # Create a grid of points on the map
    x = np.linspace(0, map_width, num_points_x)
    y = np.linspace(0, map_height, num_points_y)
    X, Y = np.meshgrid(x, y)
    Z = np.zeros_like(X)  # All points on the Z=0 plane

    # Reshape to get (N, 3) array
    map_points = np.stack((X.ravel(), Y.ravel(), Z.ravel()), axis=1).astype(np.float32)

    # 2. Define Camera Parameters
    camera_position = np.array([0, 0, 40], dtype=np.float32)  # Camera at (0, 0, 40) meters
    pitch_angle = 20  # degrees
    focal_length = 50  #  millimeters (example)
    image_width = 640  # pixels
    image_height = 480 # pixels
    principal_point_x = image_width / 2
    principal_point_y = image_height / 2

    # Camera Matrix
    camera_matrix = np.array([
        [focal_length, 0, principal_point_x],
        [0, focal_length, principal_point_y],
        [0, 0, 1],
    ], dtype=np.float32)

    # 3. Calculate Rotation Matrix (Pitch around X-axis)
    pitch_rad = np.radians(pitch_angle)
    R_pitch = np.array([
        [1, 0, 0],
        [0, np.cos(pitch_rad), -np.sin(pitch_rad)],
        [0, np.sin(pitch_rad), np.cos(pitch_rad)],
    ], dtype=np.float32)

    # Since the camera is looking down, we need to rotate it.
    #  We'll rotate it 180 degrees around the Y-axis and then apply the pitch.
    R_look_down = np.array([
        [-1, 0, 0],
        [0, 1, 0],
        [0, 0, -1]
    ], dtype=np.float32)

    R = np.dot(R_pitch, R_look_down).astype(np.float32) # Added astype

    # 4. Calculate Translation Vector
    t = camera_position.reshape(3, 1)

    # 5. Project Map Points to Image Plane
    #   Use cv2.projectPoints
    image_points, _ = cv2.projectPoints(map_points, R, t, camera_matrix, None)
    image_points = image_points.reshape(-1, 2)  # Reshape to (N, 2)

    return image_points, map_points, camera_matrix, R, t

def visualize_projection(image_points, map_points, camera_position, R, t):
    """
    Visualizes the map, camera, and projected points.

    Args:
        image_points: 2D numpy array of image point coordinates.
        map_points: 3D numpy array of map point coordinates.
        camera_position: 3D numpy array of camera position.
        R: 3x3 rotation matrix.
        t: 3x1 translation vector.
    """
    fig = plt.figure(figsize=(12, 8))
    ax = fig.add_subplot(111, projection='3d')

    # Plot Map Points
    ax.scatter(map_points[:, 0], map_points[:, 1], map_points[:, 2], label='Map Points', color='blue')

    # Plot Camera Position
    ax.scatter(camera_position[0], camera_position[1], camera_position[2], label='Camera Position', color='red', marker='o', s=100)

    # Plot Camera Coordinate Axes
    #   Draw the camera's axes
    camera_axes_length = 20  # Length of the axes

    # Camera Z axis (forward) in world coordinates
    camera_z_axis = camera_position + np.dot(R.T, np.array([0, 0, camera_axes_length]).reshape(3, 1)).ravel()
    ax.plot([camera_position[0], camera_z_axis[0]],
            [camera_position[1], camera_z_axis[1]],
            [camera_position[2], camera_z_axis[2]], 'g-', label='Camera Z')  # Green

    # Camera X axis (right) in world coordinates
    camera_x_axis = camera_position + np.dot(R.T, np.array([camera_axes_length, 0, 0]).reshape(3, 1)).ravel()
    ax.plot([camera_position[0], camera_x_axis[0]],
            [camera_position[1], camera_x_axis[1]],
            [camera_position[2], camera_x_axis[2]], 'r-', label='Camera X')  # Red

    # Camera Y axis (down) in world coordinates
    camera_y_axis = camera_position + np.dot(R.T, np.array([0, camera_axes_length, 0]).reshape(3, 1)).ravel()
    ax.plot([camera_position[0], camera_y_axis[0]],
            [camera_position[1], camera_y_axis[1]],
            [camera_position[2], camera_y_axis[2]], 'b-', label='Camera Y')  # Blue


    # Plot lines from map points to image plane (projection) - visualize a subset for clarity
    for i in range(0, len(map_points), 2):  # Plot every other point for clarity
        ax.plot(
            [map_points[i, 0], camera_position[0]],
            [map_points[i, 1], camera_position[1]],
            [map_points[i, 2], camera_position[2]],
            'k--',
            alpha=0.3,
        )

    ax.set_xlabel('X Map (meters)')
    ax.set_ylabel('Y Map (meters)')
    ax.set_zlabel('Z (meters)')
    ax.set_title('Camera Projection with 20-degree Pitch')
    ax.legend()
    ax.view_init(elev=30, azim=-60)  # Adjust view angle for better visualization
    plt.show()

    # Plot the image points
    plt.figure()
    plt.imshow(np.zeros((480, 640)), extent=[0, 640, 480, 0]) # Create a black image and set the coordinates.
    plt.scatter(image_points[:, 0], image_points[:, 1], c='red', marker='x')
    plt.title('Projected Image Points')
    plt.xlabel('X Image (pixels)')
    plt.ylabel('Y Image (pixels)')
    plt.show()

if __name__ == "__main__":
    
    
    image_points, map_points, camera_matrix, R, t = create_map_and_camera_projection()
    visualize_projection(image_points, map_points, np.array([0,0,40]), R, t) #camera position was hardcoded.
    print(f"Camera Matrix:\n{camera_matrix}")
    print(f"Rotation Matrix:\n{R}")
    print(f"Translation Vector:\n{t}")
