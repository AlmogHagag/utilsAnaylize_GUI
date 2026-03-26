import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import math
import plotly.io as pio
pio.renderers.default = 'browser'
import plotly.graph_objects as go
import cv2
import copy
import matplotlib.cm as cm


def plotCameraPlotly(vC, mRot, ortho_resize, PtsOrthoFullOrtho_, arrow_length=250, rescale=4):

    
    mapRe = cv2.resize(ortho_resize, (ortho_resize.shape[1]//rescale, ortho_resize.shape[0]//rescale))
    gray_img = cv2.cvtColor(mapRe, cv2.COLOR_BGR2GRAY)
        
    
    img = gray_img / 255.0
    y_extent, x_extent = img.shape
    # Create meshgrid
    x = np.linspace(0, x_extent, x_extent); y = np.linspace(0, y_extent, y_extent); x, y = np.meshgrid(x, y); z = np.zeros_like(x)
    pts_x = PtsOrthoFullOrtho_[:, 0] / rescale
    pts_y = PtsOrthoFullOrtho_[:, 1] / rescale
    pts_z = -1 * np.ones_like(pts_x)  # Set z = -1

    vC_x, vC_y, vC_z = vC[0]/rescale, vC[1]/rescale, vC[2]/rescale

    fig = go.Figure()
    fig.add_trace(go.Surface( x=x, y=y, z=z, surfacecolor=img, colorscale='gray', showscale=False, cmin=0, cmax=1, opacity=1.0,))
    fig.add_trace(go.Scatter3d(x=pts_x, y=pts_y, z=pts_z, mode='markers', marker=dict(size=4, color='red'),  name='3D Points',))
    fig.add_trace(go.Scatter3d( x=[vC_x], y=[vC_y],z=[vC_z], mode='markers', marker=dict(size=7, color='blue'), name='Camera',))
    camera_origin = np.array([vC_x, vC_y, vC_z])
    fig.update_layout( scene=dict(  zaxis=dict(range=[vC_z-20, 10]),  aspectmode='data', ), title='3D Camera and Image Overlay', showlegend=True )
    R = mRot  # Ensure this is a 3x3 matrix (rotation matrix)
    x_axis_end = camera_origin + arrow_length * R[0, :]
    fig.add_trace(go.Scatter3d(x=[camera_origin[0], x_axis_end[0]], y=[camera_origin[1], x_axis_end[1]], z=[camera_origin[2], x_axis_end[2]],  mode='lines',
        line=dict(color='red', width=5),  name='X Axis' ))
    y_axis_end = camera_origin + arrow_length * R[1, :]
    fig.add_trace(go.Scatter3d( x=[camera_origin[0], y_axis_end[0]], y=[camera_origin[1], y_axis_end[1]], z=[camera_origin[2], y_axis_end[2]], mode='lines',
        line=dict(color='green', width=5), name='Y Axis' ))
    z_axis_end = camera_origin + arrow_length * R[2, :]
    fig.add_trace(go.Scatter3d( x=[camera_origin[0], z_axis_end[0]],  y=[camera_origin[1], z_axis_end[1]],  z=[camera_origin[2], z_axis_end[2]],  mode='lines',
        line=dict(color='blue', width=5),  name='Z Axis' ))
    fig.show()


def plot_camera_trajectory_with_map(rotations, positions, map_image, map_origin=(0, 0), map_scale=1.0, scale=0.1):
    """
    Plot camera positions and orientation in 3D, with a map image placed on the z=0 plane.

    Parameters:
    - rotations: list of 3x3 rotation matrices (numpy arrays)
    - positions: list of 3D translation vectors (numpy arrays)
    - map_image: 2D or 3D numpy array (loaded via cv2.imread or plt.imread)
    - map_origin: (x, y) coordinate of the image's bottom-left corner in world coordinates
    - map_scale: size of one image pixel in world units (e.g., meters per pixel)
    - scale: length of the orientation axis vectors
    """
    fig = plt.figure()
    ax = fig.add_subplot(111, projection='3d')

    # Plot image on z=0
    h, w = map_image.shape[:2]
    x0, y0 = map_origin
    x_range = np.linspace(x0, x0 + w * map_scale, w)
    y_range = np.linspace(y0, y0 + h * map_scale, h)
    x_grid, y_grid = np.meshgrid(x_range, y_range[::-1])  # flip vertically
    z_grid = np.zeros_like(x_grid)

    if map_image.ndim == 2:  # grayscale
        map_rgb = cm.gray(map_image / 255.0)
    else:  # color image
        map_rgb = map_image[..., ::-1] / 255.0  # Convert BGR to RGB

    ax.plot_surface(x_grid, y_grid, z_grid, rstride=1, cstride=1, facecolors=map_rgb, shade=False)

    # Plot trajectory
    positions = np.array(positions)
    ax.plot(positions[:, 0], positions[:, 1], positions[:, 2], 'k.-', label='Trajectory')

    # Plot orientations
    for i, (R, t) in enumerate(zip(rotations, positions)):
        origin = t.reshape(3)
        x_axis = origin + scale * R[:, 0]  # Red for X
        y_axis = origin + scale * R[:, 1]  # Green for Y
        z_axis = origin + scale * R[:, 2]  # Blue for Z

        ax.plot([origin[0], x_axis[0]], [origin[1], x_axis[1]], [origin[2], x_axis[2]], 'r')
        ax.plot([origin[0], y_axis[0]], [origin[1], y_axis[1]], [origin[2], y_axis[2]], 'g')
        ax.plot([origin[0], z_axis[0]], [origin[1], z_axis[1]], [origin[2], z_axis[2]], 'b')
        ax.text(*origin, f"{i}", color='k', fontsize=8)

    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")
    ax.set_title("Camera Trajectory on Map")
    ax.view_init(elev=60, azim=-90)
    plt.tight_layout()
    plt.show()
    
    
def plot_camera_and_plane(rotation_matrix, camera_position, plane_equation=(0, 0, 1, 0)):
    """
    Plots the camera position, its orientation, and a plane.

    Args:
        rotation_matrix (numpy.ndarray): A 3x3 rotation matrix representing the camera's orientation.
        camera_position (numpy.ndarray): A 1x3 array representing the camera's position (x, y, z).
        plane_equation (tuple, optional):  Coefficients of the plane equation (A, B, C, D) for Ax + By + Cz + D = 0.
                                         Defaults to (0, 0, 1, 0) which represents the z=0 plane.
    """
    if not isinstance(rotation_matrix, np.ndarray) or rotation_matrix.shape != (3, 3):
        raise ValueError("Rotation matrix must be a 3x3 NumPy array.")
    if not isinstance(camera_position, np.ndarray) or camera_position.shape != (3,):
        raise ValueError("Camera position must be a 1x3 NumPy array.")

    # Extract camera orientation (direction vectors) from the rotation matrix
    camera_direction_x = rotation_matrix[:, 0]  # Camera's local x-axis
    camera_direction_y = rotation_matrix[:, 1]  # Camera's local y-axis
    camera_direction_z = rotation_matrix[:, 2]  # Camera's local z-axis (forward direction)

    # Create a 3D plot
    fig = plt.figure(figsize=(10, 10))
    ax = fig.add_subplot(111, projection='3d')

    # 1. Plot the Plane
    # Create a grid of points on the plane
    xx, yy = np.meshgrid(np.linspace(-5, 5, 20), np.linspace(-5, 5, 20))
    A, B, C, D = plane_equation
    if C != 0:
      zz = (-A * xx - B * yy - D) / C
      ax.plot_surface(xx, yy, zz, alpha=0.2, color='b')  # Make the plane semi-transparent
    elif A == 0 and B ==0 and C==0:
        pass
    else:
       if A != 0:
         x = -D/A
         ax.plot([x,x],[-5,5],[-5,5],'b')
       elif B!=0:
         y = -D/B
         ax.plot([-5,5],[y,y],[-5,5],'b')
       elif C != 0:
         z = -D/C
         ax.plot([-5,5],[-5,5],[z,z],'b')

    # 2. Plot the Camera Position
    ax.scatter(camera_position[0], camera_position[1], camera_position[2], color='r', marker='o', s=100, label='Camera Position')

    # 3. Plot the Camera Orientation (Direction Vectors)
    # Scale the direction vectors for visualization
    scale = 2000
    ax.quiver(camera_position[0], camera_position[1], camera_position[2],
              camera_direction_x[0] * scale, camera_direction_x[1] * scale, camera_direction_x[2] * scale,
              color='r', arrow_length_ratio=0.1, label='Camera X-axis')  # x-axis in red

    ax.quiver(camera_position[0], camera_position[1], camera_position[2],
              camera_direction_y[0] * scale, camera_direction_y[1] * scale, camera_direction_y[2] * scale,
              color='g', arrow_length_ratio=0.1, label='Camera Y-axis')  # y-axis in green

    ax.quiver(camera_position[0], camera_position[1], camera_position[2],
              camera_direction_z[0] * scale, camera_direction_z[1] * scale, camera_direction_z[2] * scale,
              color='b', arrow_length_ratio=0.1, label='Camera Z-axis')  # z-axis (forward) in blue

    # Set the axis limits
    max_range = np.max(np.abs(camera_position)) + 3
    ax.set_xlim([-max_range, max_range])
    ax.set_ylim([-max_range, max_range])
    ax.set_zlim([-max_range, max_range])
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')
    ax.set_title('Camera Position and Orientation with Plane')
    ax.legend()

    # Display the plot
    plt.show()

if __name__ == "__main__":
    # Example camera rotation matrix and position
    rotation_matrix = np.array([[ 0.8061048, -0.606053 ,  0.3791165],
       [-0.5889803, -0.5049284,  0.4443918],
       [ 0.0574226, -0.5944549, -0.7639785]])
    
    camera_position = np.array([0, 0, 50])  # Camera at (0, 0, 5)

    plot_camera_and_plane(rotation_matrix, camera_position)

    rotation_matrix_2 = np.array([[ 0.8061048, -0.606053 ,  0.3791165],
       [-0.5889803, -0.5049284,  0.4443918],
       [ 0.0574226, -0.5944549, -0.7639785]])
    
    
    camera_position_2 = np.array([2, 2, 2])
    plot_camera_and_plane(rotation_matrix_2, camera_position_2, plane_equation=(1, 1, 0, -4))
