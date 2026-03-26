import cv2
import numpy as np
import random
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # Import for 3D plotting
np.set_printoptions(precision=7, suppress=True)

def create_camera_matrix(fx, fy, cx, cy):
    """
    Creates the camera intrinsic matrix.

    Args:
        fx: Focal length in x-direction (pixels).
        fy: Focal length in y-direction (pixels).
        cx: x-coordinate of the principal point (pixels).
        cy: y-coordinate of the principal point (pixels).

    Returns:
        A 3x3 NumPy array representing the camera intrinsic matrix.
    """
    camera_matrix = np.array(
        [[fx, 0, cx],
         [0, fy, cy],
         [0, 0, 1]], dtype=np.float64
    )
    return camera_matrix

def create_3d_points(num_points, intersection_points, x_range=(-5, 5), y_range=(-5, 5), z=0):
    """
    Creates 3D points on the ground plane (z=0).

    Args:
        num_points: The number of 3D points to generate.
        x_range: The range of x-coordinates.
        y_range: The range of y-coordinates.
        z: The z-coordinate of the ground plane (default: 0).

    Returns:
        A NumPy array of shape (num_points, 3) representing the 3D points.
    """
    points_3d = []
    for _ in range(num_points):
        y = random.uniform(intersection_points[:,1].min(), intersection_points[:,1].max()) 
        x = random.uniform(intersection_points[:,0].min(), intersection_points[:,0].max())
        z = random.uniform(-8,8)
        points_3d.append([x, y, z])
    return np.array(points_3d, dtype=np.float64)


def plot_camera_and_ground(points_3d, tvec_true, camera_direction, angle_deg, intersection_points, points_2d=None, points_2d_reprojected=None):
    """
    Plots the camera, ground plane, 3D points, optical axis, and nadir vector.

    Args:
        points_3d:  (num_points, 3) array of 3D points.
        tvec_true:  (3, 1) translation vector of the camera.
        camera_direction: (3,) unit vector of the camera's optical axis.
        angle_deg:  Angle between the optical axis and the ground plane (degrees).
    """
    nadir = np.array([0, 0, -1])  # Nadir vector (pointing downwards)

    # 3D Plotting
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')

    # Plot ground plane
    ground_x = np.linspace(-10, 10, 100)
    ground_y = np.linspace(-10, 10, 100)
    ground_x, ground_y = np.meshgrid(ground_x, ground_y)
    ground_z = np.zeros_like(ground_x)
    ax.plot_surface(ground_x, ground_y, ground_z, color='gray', alpha=0.5)

    # Plot 3D points
    ax.scatter(points_3d[:, 0], points_3d[:, 1], points_3d[:, 2], color='red', label='3D Points')

    # Plot camera position
    ax.scatter(tvec_true[0], tvec_true[1], tvec_true[2], color='blue', label='Camera Position')

    # Plot camera optical axis
    axis_end_x = tvec_true[0] + 200 * camera_direction[0]  # Scale for visualization
    axis_end_y = tvec_true[1] + 200 * camera_direction[1]
    axis_end_z = tvec_true[2] + 200 * camera_direction[2]
    ax.plot([tvec_true[0], axis_end_x], [tvec_true[1], axis_end_y], [tvec_true[2], axis_end_z], color='green', label='Optical Axis')

    # Plot nadir vector
    nadir_end_x = tvec_true[0] + 200 * nadir[0]
    nadir_end_y = tvec_true[1] + 200 * nadir[1]
    nadir_end_z = tvec_true[2] + 200 * nadir[2]
    ax.plot([tvec_true[0], nadir_end_x], [tvec_true[1], nadir_end_y], [tvec_true[2], nadir_end_z], color='black', label='Nadir')
    ax.plot(intersection_points[:, 0], intersection_points[:, 1], intersection_points[:, 2], 'o', color='orange', label='Intersection Points')
    
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')
    ax.set_title(f'Camera and Ground Plane at Angle {angle_deg:.2f} degrees')
    ax.legend()
    
    
        # 2D Plot
    if points_2d is not None and points_2d_reprojected is not None:
        plt.figure(figsize=(8, 6))
        plt.plot(points_2d[:, 0], points_2d[:, 1], 'ro', label='True 2D Points')
        plt.plot(points_2d_reprojected[:, 0], points_2d_reprojected[:, 1], 'bx', label='Reprojected 2D Points')
        plt.xlabel('X Pixel Coordinate')
        plt.ylabel('Y Pixel Coordinate')
        plt.title('2D Image Points: True vs. Reprojected')
        plt.legend()
        plt.grid(True)
        # plt.show()

    plt.show()


def project_points(points_3d, camera_matrix, rvec, tvec):

    points_2d, _ = cv2.projectPoints(points_3d, rvec, tvec, camera_matrix, None)
    return points_2d.reshape(-1, 2)

def calculate_error(tvec_true, tvec_estimated):

    return np.linalg.norm(tvec_true - tvec_estimated)

def create_rotation_vector(angle_deg):

    angle_rad = np.radians(angle_deg)
    rvec = np.array([angle_rad, 0, 0], dtype=np.float64).reshape(3, 1) # Rotation around x-axis
    return rvec

def get_camera_direction(rvec):

    R, _ = cv2.Rodrigues(rvec)  # Convert rotation vector to rotation matrix
    # The optical axis is the third column of the rotation matrix
    camera_direction = R[:, 2]
    return camera_direction, R

def calculate_angle_between_vectors(v1, v2):

    v1_u = v1 / np.linalg.norm(v1)  # Normalize v1
    v2_u = v2 / np.linalg.norm(v2)  # Normalize v2
    angle_rad = np.arccos(np.clip(np.dot(v1_u, v2_u), -1.0, 1.0))  # Clip for numerical stability
    return np.degrees(angle_rad)

def estimate_pose_from_homography(H, K):

    H = H.astype(np.float64)
    K = K.astype(np.float64)
    H_inv = np.linalg.inv(K) @ H
    
    # Normalize the first column
    scale = np.linalg.norm(H_inv[:, 0])
    if scale == 0:
        raise ZeroDivisionError("Scale is zero, cannot normalize")
    H_inv = H_inv / scale

    r1 = H_inv[:, 0]
    r2 = H_inv[:, 1]
    r3 = np.cross(r1, r2)

    t = H_inv[:, 2].reshape(3, 1)

    R = np.stack([r1, r2, r3], axis=1)

    # Ensure proper rotation matrix (check determinant and handle reflection)
    if np.linalg.det(R) < 0:
        R = -R
        t = -t

    return R, t

def intersection_points_with_ground_plane(Rot, tvec_true, fx, fy, cx, cy, image_width, image_height):
    
    # Calculate intersection points
    intersection_points = []
    image_corners_2d = np.array([
        [0, 0],
        [image_width - 1, 0],
        [image_width - 1, image_height - 1],
        [0, image_height - 1]
    ], dtype=np.float32)
    
    for corner_2d in image_corners_2d:
        # Convert 2D image coordinates to normalized image coordinates
        x_normalized = (corner_2d[0] - cx) / fx
        y_normalized = (corner_2d[1] - cy) / fy
        
        # Create a ray direction in camera coordinates
        ray_direction_camera = np.array([x_normalized, y_normalized, 1.0], dtype=np.float32)
        
        # Convert the ray direction to world coordinates
        ray_direction_world = Rot.T @ ray_direction_camera
        
        # Camera position in world coordinates
        camera_position_world = -Rot.T @tvec_true.reshape(3) # convert (3,1) to (3,)
        
        # Calculate intersection with ground plane (z=0)
        if ray_direction_world[2] != 0:
            t_intersect = -camera_position_world[2] / ray_direction_world[2]
            intersection_point = camera_position_world + t_intersect * ray_direction_world
            intersection_points.append(intersection_point)
        else:
            intersection_points.append(None)  # Ray is parallel to ground plane

    return np.array(intersection_points, dtype=np.float32)

def main():
    """
    Performs PnP analysis by varying the camera angle and calculating the position error.
    The PnP calculation is repeated multiple times for each angle, and the average error is used.
    For the first iteration of each angle, the camera and ground plane are plotted,
    along with the angle between the nadir and camera optical axis.
    """
    
    saveRootrEsults = "pnp_analysis_results"
    # 1. Camera Parameters
    image_width = 640
    image_height = 640
    pixel_size = 2.41e-6  # meters
    fov_x_deg = 80
    fov_y_deg = 80
    sigmaNoise3d = 3
    sigmaNoisePixel = 10
    num_points = 800
    
    for height in range(100,4000, 400): 
        
        # 2. 3D Points on Ground Plane

        # Calculate focal lengths from FOV and pixel size
        fx = (image_width / 2) / np.tan(np.radians(fov_x_deg / 2))
        fy = (image_height / 2) / np.tan(np.radians(fov_y_deg / 2))
        cx = image_width / 2
        cy = image_height / 2
        camera_matrix = create_camera_matrix(fx, fy, cx, cy)

        # 3. Camera Position
        camera_position = np.array([0, 0, height], dtype=np.float64).reshape(3, 1)  

        # 4. Angle Range
        angle_range_deg = np.linspace(160, 180, 10)  # Angles from 30 to 90 degrees

        # 5. PnP Analysis
        num_trials = 200  # Number of trials per angle
        errors_pnp = []
        angles = []
        errors_homography = []
        first_iteration = True # Added to control when to plot
        for angle_deg in angle_range_deg:
            rvec_true = create_rotation_vector(angle_deg)
            tvec_true = camera_position
            camera_direction, Rot = get_camera_direction(rvec_true)
            intersection_points = intersection_points_with_ground_plane(Rot, tvec_true, fx, fy, cx, cy, image_width, image_height)
            
            angle_errors_pnp = []
            angle_errors_homography = []
            # first_iteration = True # Added to control when to plot
            for i in range(num_trials):
                
                points_3d = create_3d_points(num_points*10, intersection_points) + sigmaNoise3d*np.random.randn(num_points*10, 3) # Add noise to 3D points
                camera_direction, Rot = get_camera_direction(rvec_true)
                points_2dTrue_ = project_points(intersection_points, camera_matrix, rvec_true, tvec_true)

                points_2dTrue = project_points(points_3d, camera_matrix, rvec_true, tvec_true)
                indY = np.logical_and(points_2dTrue[:,1]>0, points_2dTrue[:,1]<image_width)
                indX = np.logical_and(points_2dTrue[:,0]>0, points_2dTrue[:,0]<image_height)
                ind = np.logical_and(indX, indY)
                if ind.sum() < num_points:
                    continue
                
                points_3d = points_3d[ind,:] # Select only the first num_points valid points
                points_2d = points_2dTrue[ind,:] + sigmaNoisePixel*np.random.randn(points_2dTrue[ind,:].shape[0], 2) # Add noise to 3D points
                points_3d = points_3d[:num_points,:] # Select only the first num_points valid points
                points_2d = points_2d[:num_points,:] # Select only the first num_points valid points
                
                print('why we do not normalize the points?')
                print('why we do not normalize the points?')
                print('why we do not normalize the points?')
                print('why we do not normalize the points?')
                print('why we do not normalize the points?')
                print('Must normlize opencv do not do that !!!!!!!!!!!!!!!!')
                # mean_utm = np.mean(pt2TestPNPutm, axis=0)                       # 1. Compute mean (centroid) of the 3D points
                # pt2_utm_centered = pt2TestPNPutm - mean_utm                     # 2. Shift points to be centered at zero
                # max_dist = np.max(np.linalg.norm(pt2_utm_centered, axis=1))     # 3. Find the maximum absolute distance from the centroid
                # scale = 1.0 / max_dist                                          # 4. Scale points to fit within a reasonable range (e.g., [-1, 1])
                # pt2_utm_normalized = pt2_utm_centered * scale
                
                # Use PnP to estimate camera pose
                # _, rvec_estimated, tvec_estimated = cv2.solvePnP(points_3d, points_2d, camera_matrix, None)   
                _, rvec_estimated, tvec_estimated, mask = cv2.solvePnPRansac(points_3d, points_2d, camera_matrix, None, reprojectionError=5.0, confidence=0.99, flags=cv2.SOLVEPNP_ITERATIVE)
                '''cv2.solvePnPRansac` is much more robust to outliers.  The `reprojectionError` parameter sets the maximum allowed reprojection error for a point to be considered an inlier.
                A suitable value needs to be chosen experimentally. The  `confidence` parameter specifies a desired confidence level.'''
                
                # Reproject the 3D points using the estimated pose
                points_2d_reprojected, _ = cv2.projectPoints(points_3d, rvec_estimated, tvec_estimated, camera_matrix, None)  
                        
                # Calculate error
                error = calculate_error(tvec_true, tvec_estimated)
                angle_errors_pnp.append(error)
                
                # Estimate pose from homography
                try:
                    H, _ = cv2.findHomography(points_3d[:, :2], points_2d)
                    R_homography, t_homography = estimate_pose_from_homography(H, camera_matrix)
                    # Since Homography gives R, t in camera frame, convert it to world frame.
                    t_homography_world =  t_homography
                    error_homography = calculate_error(tvec_true, t_homography_world)
                    angle_errors_homography.append(error_homography)
                except Exception as e:
                    print(f"Homography failed: {e}")
                    angle_errors_homography.append(float('inf')) #  set a large error value
                
                if i == -1 and first_iteration: #plot for the first iteration
                    # Calculate camera direction
                    camera_direction, Rot = get_camera_direction(rvec_true)
                    angle_to_nadir = calculate_angle_between_vectors(camera_direction, np.array([0, 0, -1]))
                    print(f"Angle between optical axis and nadir: {angle_to_nadir:.2f} degrees,  intended angle = {angle_deg:.2f}")
                    plot_camera_and_ground(points_3d, tvec_true, camera_direction, angle_deg, intersection_points, points_2d, points_2d_reprojected.reshape(-1, 2))
                    first_iteration = False

            # Average error over all trials for the current angle
            avg_error_pnp = np.mean(angle_errors_pnp)
            avg_error_homography = np.mean(angle_errors_homography)
            errors_pnp.append(avg_error_pnp)
            errors_homography.append(avg_error_homography)
            angles.append(angle_deg)


            # Average error over all trials for the current angle
            print(f"Angle: {angle_deg:.2f} degrees, Average Error: {avg_error_pnp:.4f} meters")

        # 6. Output Results (Error vs. Angle Plot)
        plt.plot(angles, errors_pnp)
        plt.plot(angles, errors_homography,'r')

        plt.xlabel("Angle between Optical Axis and Ground (degrees)")
        plt.ylabel("Average Camera Position Error (meters)")
        plt.title("PnP Analysis: Average Position Error vs. Camera Angle")
        
        
        # 6. Output Results (Error vs. Angle Plot)
        plt.plot(angles, errors_pnp, label='PnP')
        plt.plot(angles, errors_homography, 'r', label='Homography')
        plt.xlabel("Angle between Optical Axis and Ground (degrees)")
        plt.ylabel("Average Camera Position Error (meters)")
        plt.title(f"PnP Analysis: Average Position Error vs. Camera Angle\n"
                f"fov_x_deg={fov_x_deg}, fov_y_deg={fov_y_deg}, sigmaNoise3d={sigmaNoise3d}, sigmaNoisePixel={sigmaNoisePixel}, height={height},\n num_points={num_points}")
        plt.grid(True)
        plt.legend()
        
        PNG_NAME = f"pnp_analysis_plot_fov_x_{fov_x_deg}_fov_y_{fov_y_deg}_sigmaNoise3d_{sigmaNoise3d}_sigmaNoisePixel_{sigmaNoisePixel}_height_{height}_num_points_{num_points}.png"
        plt.savefig("./scripts/pnp/saveRootResults/" + PNG_NAME + ".png")
        # plt.show()
        plt.close('all')
    

if __name__ == "__main__":
    main()
