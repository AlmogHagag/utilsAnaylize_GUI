import numpy as np
import cv2
import pickle
import os
import matplotlib.pyplot as plt


debugFlag = 0
MODEL = 'fisheye'  # 'standard' or 'fisheye'

# load points from navScript debug
root = 'C:/Users/Almog/OneDrive - Israel Aerospace Industries/Documents/Almog/data/'
# debugFolder = 'Debug_frames_1800_5800_crash_on_open_landscape'
debugFolder = 'Debug_frames_6400_9000_end_of_ortho'

debugFolder = ['asdod/Debug_frames_6400_9000_end_of_ortho', 'asdod/Debug_frames_1800_5800_crash_on_open_landscape',
               'session_2026-01-04_15-10-34_128/debug']
min_points_per_frame = 700

orthoRes = 0.5579188483  # meters per pixel

if debugFlag:
    file = open(root + '/pickleResultsTrajec/ortho.p', 'rb')
    ortho_  = pickle.load(file)
    ortho = cv2.cvtColor(ortho_['ortho'],cv2.COLOR_BGR2RGB)
    file.close()  
    
def load_ortho_points(root, debugFolder):
    
    ptCorrList = []
    filesDebug = np.sort(np.array([file_[5:-2] for file_   in os.listdir(root + debugFolder)], np.int32))
    
    for file in filesDebug[5::5]:
        file = open(root + debugFolder + '/debug' + str(file) + '.p', 'rb')
        debugFrame = pickle.load(file)
        file.close()

        patchPos = debugFrame['patchPos']
        ptOnSourceNavImage = debugFrame['ptOnSourceNavIm']
        PtsOrthoLast = debugFrame['PtsOrthoLast']

        ptCorr = {
            'frameName': debugFrame['frameName'],
            'sensorPt': ptOnSourceNavImage,
            'OrthoPt': PtsOrthoLast,
            'patchPos': patchPos
        }
        ptCorrList.append(ptCorr)
        
        debugFlag = 0
        if debugFlag:
            imNav = cv2.imread(root + 'frames/' + debugFrame['frameName'] )
            fig, ax = plt.subplots(1,2, num=1)
            ax[0].imshow(imNav)
            ax[0].scatter(ptOnSourceNavImage[:, 0], ptOnSourceNavImage[:, 1], c='r', s=10)
            ax[0].set_title('Drone Image with Points')
            ax[1].imshow(ortho[patchPos[1]:patchPos[1]+1500 ,patchPos[0]:patchPos[0]+1500, :])
            ax[1].scatter(PtsOrthoLast[:,0], PtsOrthoLast[:,1], c='b', s=10)
            ax[1].set_title('Ortho Image with Points')
            plt.show()
            
    return ptCorrList

ptCorrList = []
for debugFolder_ in debugFolder:
    ptCorrList_ = load_ortho_points(root, debugFolder_)
    ptCorrList.extend(ptCorrList_)

# Step 1: Prepare your correspondences
# You need matched points between ortho and drone images across multiple frames

# Example structure for one image:
# ortho_points: Nx2 array of (x,y) in ortho image pixels
# drone_points: Nx2 array of (x,y) in drone image pixels

# Convert ortho pixel coordinates to 3D world coordinates
def ortho_to_3d(ortho_points, gsd=0.5, terrain_height=0):
    """
    Convert ortho image points to 3D world coordinates
    
    ortho_points: Nx2 array of pixel coordinates in ortho image
    gsd: ground sampling distance in meters/pixel
    terrain_height: average terrain elevation (if known)
    """
    world_points = np.zeros((len(ortho_points), 3), dtype=np.float32)
    world_points[:, 0] = ortho_points[:, 0] * gsd  # X
    world_points[:, 1] = ortho_points[:, 1] * gsd  # Y
    world_points[:, 2] = terrain_height  # Z (assuming flat terrain)
    
    return world_points

# Step 2: Calibration function
def calibrate_camera(all_world_points, all_image_points, image_size):
    """
    Calibrate camera using world-to-image correspondences
    
    all_world_points: list of Nx3 arrays (one per image)
    all_image_points: list of Nx2 arrays (one per image)
    image_size: (width, height) of drone images
    """
    
    # Initial guess for camera matrix based on 95° FOV
    width, height = image_size
    # For 95° horizontal FOV: fx ≈ width / (2 * tan(47.5°))
    fx_initial = width / (2 * np.tan(np.radians(47.5)))
    fy_initial = fx_initial  # assume square pixels initially
    
    camera_matrix_init = np.array([
        [fx_initial, 0, width/2],
        [0, fy_initial, height/2],
        [0, 0, 1]
    ], dtype=np.float32)
    
    # Distortion coefficients (will be estimated)
    dist_coeffs_init = np.zeros(5)
    
    # Calibration flags
    flags = (cv2.CALIB_USE_INTRINSIC_GUESS |
             cv2.CALIB_FIX_ASPECT_RATIO)  # Remove this if fx ≠ fy
    
    # Run calibration
    ret, camera_matrix, dist_coeffs, rvecs, tvecs = cv2.calibrateCamera(
        all_world_points,
        all_image_points,
        image_size,
        camera_matrix_init,
        dist_coeffs_init,
        flags=flags
    )
    
    return ret, camera_matrix, dist_coeffs, rvecs, tvecs

def calibrate_camera_fisheye(all_world_points, all_image_points, image_size):
    """
    Calibrate using cv2.fisheye (Kannala-Brandt model).
    Better suited for wide-angle / fisheye lenses (FOV > 80°).
    Distortion vector D has 4 radial coefficients (k1..k4), no tangential.
    """
    width, height = image_size
    fx_initial = width / (2 * np.tan(np.radians(47.5)))

    K_init = np.array([
        [fx_initial, 0, width / 2],
        [0, fx_initial, height / 2],
        [0, 0, 1]
    ], dtype=np.float64)

    D_init = np.zeros((4, 1), dtype=np.float64)

    # fisheye API requires Nx1x3 (world) and Nx1x2 (image), float64
    obj_pts = [pts.reshape(-1, 1, 3).astype(np.float64) for pts in all_world_points]
    img_pts = [pts.reshape(-1, 1, 2).astype(np.float64) for pts in all_image_points]

    flags = (cv2.fisheye.CALIB_USE_INTRINSIC_GUESS |
             cv2.fisheye.CALIB_FIX_SKEW |
             cv2.fisheye.CALIB_RECOMPUTE_EXTRINSIC)

    ret, K, D, rvecs, tvecs = cv2.fisheye.calibrate(
        obj_pts, img_pts, image_size,
        K_init, D_init,
        flags=flags
    )

    return ret, K, D, rvecs, tvecs

def project_points(world_pts, rvec, tvec, K, D):
    """Project 3D points using the active MODEL (standard or fisheye)."""
    if MODEL == 'fisheye':
        projected, _ = cv2.fisheye.projectPoints(
            world_pts.reshape(-1, 1, 3).astype(np.float64),
            rvec, tvec, K, D
        )
    else:
        projected, _ = cv2.projectPoints(world_pts, rvec, tvec, K, D)
    return projected.reshape(-1, 2)

# Step 3: Example usage
def main(ptCorrList= ptCorrList):
    image_size = (640, 512)  # width, height
    
    # Load your correspondence data
    # This is where you'd load your matched points
    all_world_points = []
    all_image_points = []
    
    # For each drone image with correspondences:
    for i in range(len(ptCorrList)):
        # Load matched points for this image
        ortho_pts = ptCorrList[i]['OrthoPt']    # Nx2 ortho pixel coords -> becomes 3D world
        drone_pts = ptCorrList[i]['sensorPt']   # Nx2 sensor pixel coords -> 2D image points

        # Convert ortho points to 3D world coordinates
        world_pts = ortho_to_3d(ortho_pts, gsd=orthoRes)

        all_world_points.append(world_pts)
        all_image_points.append(drone_pts.astype(np.float32))



    # --- iterative outlier removal ---
    for iteration in range(4):
        if MODEL == 'fisheye':
            ret, camera_matrix, dist_coeffs, rvecs, tvecs = calibrate_camera_fisheye(
                all_world_points, all_image_points, image_size
            )
        else:
            ret, camera_matrix, dist_coeffs, rvecs, tvecs = calibrate_camera(
                all_world_points, all_image_points, image_size
            )
        cleaned_world = []
        cleaned_image = []
        removed_pts = 0
        removed_frames = 0

        for i in range(len(all_world_points)):
            proj = project_points(all_world_points[i], rvecs[i], tvecs[i],
                                  camera_matrix, dist_coeffs)
            errors = np.sqrt(np.sum((proj - all_image_points[i])**2, axis=1))

            # adaptive threshold: 1.8x median error per frame
            thresh = 1.8 * np.median(errors)
            thresh = 15.0 if thresh > 15.0 else thresh
            mask = errors <= thresh
            removed_pts += int((~mask).sum())

            if mask.sum() >= min_points_per_frame or errors.max() > 45.0:
                cleaned_world.append(all_world_points[i][mask])
                cleaned_image.append(all_image_points[i][mask])
            else:
                removed_frames += 1

        print(f"Iter {iteration}: removed {removed_frames} frames, {removed_pts} pts  "
              f"({len(cleaned_world)} views remain)")

        if removed_frames == 0 and removed_pts == 0:
            break  # converged
        all_world_points = cleaned_world
        all_image_points = cleaned_image

    # --- final calibration on cleaned data ---
    if MODEL == 'fisheye':
        ret, camera_matrix, dist_coeffs, rvecs, tvecs = calibrate_camera_fisheye(
            all_world_points, all_image_points, image_size
        )
    else:
        ret, camera_matrix, dist_coeffs, rvecs, tvecs = calibrate_camera(
            all_world_points, all_image_points, image_size
        )

    fx = camera_matrix[0, 0]
    fy = camera_matrix[1, 1]
    cx = camera_matrix[0, 2]
    cy = camera_matrix[1, 2]


    print(f"\nReprojection error: {ret:.4f} pixels")
    print(f"\nIntrinsic Parameters:")
    print(f"Focal length: fx={fx:.2f}, fy={fy:.2f}")
    print(f"Principal point: cx={cx:.2f}, cy={cy:.2f}")
    print(f"\nDistortion coefficients ({MODEL} model):")
    if MODEL == 'fisheye':
        k1, k2, k3, k4 = dist_coeffs.ravel()
        print(f"  k1={k1:.6f}, k2={k2:.6f}, k3={k3:.6f}, k4={k4:.6f}")
    else:
        k1, k2, p1, p2, k3 = dist_coeffs.ravel()
        print(f"  Radial:     k1={k1:.6f}, k2={k2:.6f}, k3={k3:.6f}")
        print(f"  Tangential: p1={p1:.6f}, p2={p2:.6f}")

    # --- diagnostics: per-frame error + error vs distance from center ---
    print(f"\nViews after cleaning: {len(all_world_points)}")
    all_distances = []
    all_errors = []
    for i in range(len(all_world_points)):
        proj = project_points(all_world_points[i], rvecs[i], tvecs[i], camera_matrix, dist_coeffs)
        errors = np.sqrt(np.sum((proj - all_image_points[i])**2, axis=1))
        distances = np.sqrt((all_image_points[i][:, 0] - cx)**2 + (all_image_points[i][:, 1] - cy)**2)
        print(f"  Frame {i}: {len(errors)} pts, mean err={errors.mean():.2f}, max err={errors.max():.2f} px")
        all_distances.extend(distances.tolist())
        all_errors.extend(errors.tolist())

    _, axes = plt.subplots(1, 2, figsize=(14, 5))

    # plot 1: error vs distance from center (distortion diagnostic)
    axes[0].scatter(all_distances, all_errors, s=5, alpha=0.5)
    axes[0].set_xlabel('Distance from principal point (px)')
    axes[0].set_ylabel('Reprojection error (px)')
    axes[0].set_title('Flat = noise limit | Increasing = unmodeled distortion')
    axes[0].grid(True)

    # plot 2: error histogram
    axes[1].hist(all_errors, bins=100, color='steelblue')
    axes[1].set_xlabel('Reprojection error (px)')
    axes[1].set_ylabel('Count')
    axes[1].set_title('Error distribution after cleaning')
    axes[1].grid(True)

    plt.tight_layout()
    plt.show()

    # Save calibration results to pickle
    calib_results = {
        'camera_matrix': camera_matrix,
        'dist_coeffs': dist_coeffs,
        'reprojection_error': ret,
        'image_size': image_size,
        'model': MODEL
    }
    if len(debugFolder)>0:
            with open(root + '/' + MODEL + "_camera_calibration_" + str(len(debugFolder)) + "_sets" +  ".p", 'wb') as f:
                pickle.dump(calib_results, f)
    else:
            with open(root + '/' + MODEL + "_camera_calibration_" + debugFolder + "_sets" +  ".p", 'wb') as f:
                pickle.dump(calib_results, f)
    
    print(f"\nCalibration saved to {root}/" + MODEL + "_camera_calibration_" + str(len(debugFolder)) + "_sets" +  ".p")

    return camera_matrix, dist_coeffs



def undistort_frame(image, camera_matrix, dist_coeffs, alpha=1.0):
    """
    Undistort a single frame.
    Standard model: alpha 0=crop to valid pixels, 1=full frame (may have black borders)
    Fisheye model:  alpha is output focal length scale (1.0=same fx, <1=zoom out, >1=zoom in/crop)
    Returns: undistorted image, new camera matrix, roi
    """
    h, w = image.shape[:2]
    if MODEL == 'fisheye':
        Knew = camera_matrix.copy()
        Knew[0, 0] *= alpha
        Knew[1, 1] *= alpha

        fx, fy = camera_matrix[0, 0], camera_matrix[1, 1]
        cx, cy = camera_matrix[0, 2], camera_matrix[1, 2]
        fx_new, fy_new = Knew[0, 0], Knew[1, 1]
        cx_new, cy_new = Knew[0, 2], Knew[1, 2]
        k1, k2, k3, k4 = dist_coeffs.ravel()

        # grid of output (undistorted) pixel coordinates
        u_grid, v_grid = np.meshgrid(np.arange(w, dtype=np.float64),
                                     np.arange(h, dtype=np.float64))

        # output pixel -> undistorted normalized coordinates
        x_u = (u_grid - cx_new) / fx_new
        y_u = (v_grid - cy_new) / fy_new

        # undistorted normalized -> theta (pinhole: r = tan(theta))
        r = np.sqrt(x_u**2 + y_u**2)
        theta = np.arctan(r)

        # Kannala-Brandt: apply distortion to get distorted radius
        t2 = theta * theta
        theta_d = theta * (1 + t2 * (k1 + t2 * (k2 + t2 * (k3 + t2 * k4))))

        # distorted normalized coordinates
        scale = np.where(r > 1e-8, theta_d / r, 1.0)
        x_d = x_u * scale
        y_d = y_u * scale

        # distorted normalized -> input pixel coordinates
        map_x = (fx * x_d + cx).astype(np.float32)
        map_y = (fy * y_d + cy).astype(np.float32)

        undistorted = cv2.remap(image, map_x, map_y, cv2.INTER_LINEAR)
        return undistorted, Knew, (0, 0, w, h)
    else:
        new_camera_matrix, roi = cv2.getOptimalNewCameraMatrix(
            camera_matrix, dist_coeffs, (w, h), alpha
        )
        undistorted = cv2.undistort(image, camera_matrix, dist_coeffs, None, new_camera_matrix)
        return undistorted, new_camera_matrix, roi


if __name__ == "__main__":
    camera_matrix, dist_coeffs = main(ptCorrList)

    # --- show original vs undistorted for a few sample frames ---
    sample_indices = [0, len(ptCorrList)//2, len(ptCorrList)-1]
    fig, axes = plt.subplots(len(sample_indices), 2, figsize=(14, 5 * len(sample_indices)))

    if MODEL=='fisheye':
        alpha_ = 0.5
    else:
        alpha_ = 1.0

    for row, idx in enumerate(sample_indices):
        img = cv2.imread(root + 'frames/' + ptCorrList[idx]['frameName'])
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        undist, _, _ = undistort_frame(img_rgb, camera_matrix, dist_coeffs, alpha=alpha_)

        axes[row, 0].imshow(img_rgb)
        axes[row, 0].set_title(f'Original  (frame {idx})')
        axes[row, 0].axis('off')
        axes[row, 1].imshow(undist)
        axes[row, 1].set_title(f'Undistorted (frame {idx})')
        axes[row, 1].axis('off')

    plt.tight_layout()
    plt.show()
    print('Done')


    