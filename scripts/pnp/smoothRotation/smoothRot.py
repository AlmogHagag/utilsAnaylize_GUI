import numpy as np
from scipy.linalg import logm, expm
import math

def vee(M):
    """
    The 'vee' operator maps a 3x3 skew-symmetric matrix (element of so(3))
    to a 3-vector (element of R^3).
    """
    if not (M.shape == (3, 3) and np.allclose(M, -M.T) and np.isclose(M[0,0], 0)):
        raise ValueError("Input matrix must be a 3x3 skew-symmetric matrix.")
    return np.array([M[2, 1], M[0, 2], M[1, 0]])

def hat(v):
    """
    The 'hat' operator maps a 3-vector (element of R^3)
    to a 3x3 skew-symmetric matrix (element of so(3)).
    """
    if not v.shape == (3,):
        raise ValueError("Input must be a 3-vector.")
    return np.array([
        [0, -v[2], v[1]],
        [v[2], 0, -v[0]],
        [-v[1], v[0], 0]
    ])

def geometric_mean_so3(rotations, max_iter=100, tol=1e-9):
    """
    Computes the geometric (Riemannian) mean of a list of rotation matrices.

    Args:
        rotations (list of np.ndarray): A list of 3x3 rotation matrices.
        max_iter (int): Maximum number of iterations for the optimization.
        tol (float): Tolerance for convergence (norm of the average error vector).

    Returns:
        np.ndarray: The 3x3 mean rotation matrix.
    """
    if not rotations:
        raise ValueError("The list of rotations cannot be empty.")

    # 1. Initial guess for the mean
    # A simple starting point could be the first rotation, or identity,
    # or the result of a simpler averaging (e.g., quaternion averaging for a better start).
    # For robust numerical stability, ensure initial guess is valid SO(3).
    mean_R = rotations[0] # np.eye(3) for identity or rotations[0]

    for i in range(max_iter):
        error_vectors = []
        for R_i in rotations:
            # Calculate the relative rotation from current mean to R_i
            delta_R = mean_R.T @ R_i # This is R_mean_to_i

            # Map the relative rotation to the Lie Algebra (so(3)) using logm
            # logm returns a skew-symmetric matrix. Use vee to get the 3-vector.
            log_delta_R_skew = logm(delta_R)
            error_vector_i = vee(log_delta_R_skew)
            error_vectors.append(error_vector_i)

        # Calculate the average of the error vectors in the Lie Algebra
        avg_error_vector = np.mean(error_vectors, axis=0)

        # Check for convergence
        if np.linalg.norm(avg_error_vector) < tol:
            break

        # Map the average error back to SO(3) using expm and update the mean
        update_R = expm(hat(avg_error_vector))
        mean_R = mean_R @ update_R
    
    return mean_R

def smooth_rotations_geodesic(rotation_list, window_size, max_iter=100, tol=1e-9):
    """
    Applies a moving geodesic average filter to a list of rotation matrices.

    Args:
        rotation_list (list of np.ndarray): The input list of 3x3 rotation matrices.
        window_size (int): The size of the smoothing window. Must be odd.
        max_iter (int): Maximum iterations for geodesic mean calculation.
        tol (float): Tolerance for geodesic mean convergence.

    Returns:
        list of np.ndarray: The list of smoothed 3x3 rotation matrices.
    """
    if window_size % 2 == 0:
        raise ValueError("window_size must be an odd number.")
    if window_size <= 0:
        raise ValueError("window_size must be positive.")
    if window_size > len(rotation_list):
        print(f"Warning: window_size ({window_size}) is larger than list length ({len(rotation_list)}). Using list length as window size.")
        window_size = len(rotation_list)


    smoothed_rotations = []
    half_window = window_size // 2
    
    for i in range(len(rotation_list)):
        # Define the window boundaries
        start_idx = max(0, i - half_window)
        end_idx = min(len(rotation_list), i + half_window + 1) # +1 because slicing is exclusive

        # Extract rotations within the current window
        current_window_rotations = rotation_list[start_idx:end_idx]

        # Compute the geodesic mean for the current window
        smoothed_R = geometric_mean_so3(current_window_rotations, max_iter=max_iter, tol=tol)
        smoothed_rotations.append(smoothed_R)

    return smoothed_rotations

# --- Example Usage ---

if __name__ == "__main__":
    
    # Generate some synthetic noisy rotation data
    num_frames = 100
    base_rotations = []
    
    # Simulate a smooth underlying rotation path (e.g., yawing)
    for i in range(num_frames):
        yaw = np.radians(i * 2.0)  # Gradually increasing yaw
        pitch = np.radians(5 * np.sin(i * 0.1)) # Small oscillation
        roll = np.radians(2 * np.cos(i * 0.05)) # Even smaller oscillation

        # Rotation matrix (NED Z-Y-X Euler angles)
        R_z = np.array([
            [math.cos(yaw), -math.sin(yaw), 0],
            [math.sin(yaw), math.cos(yaw), 0],
            [0, 0, 1]
        ])
        R_y = np.array([
            [math.cos(pitch), 0, math.sin(pitch)],
            [0, 1, 0],
            [-math.sin(pitch), 0, math.cos(pitch)]
        ])
        R_x = np.array([
            [1, 0, 0],
            [0, math.cos(roll), -math.sin(roll)],
            [0, math.sin(roll), math.cos(roll)]
        ])
        base_rotations.append(R_z @ R_y @ R_x)

    # Add some random noise to the rotations
    noisy_rotations = []
    np.random.seed(42)
    noise_strength = 0.02 # Radians of noise
    
    for R_base in base_rotations:
        # Generate a small random rotation (axis-angle)
        random_axis = np.random.rand(3)
        random_axis /= np.linalg.norm(random_axis)
        random_angle = np.random.uniform(-noise_strength, noise_strength)
        
        # Convert axis-angle to skew-symmetric matrix (Lie Algebra)
        random_skew = hat(random_axis * random_angle)
        
        # Convert to rotation matrix (Lie Group)
        noise_R = expm(random_skew)
        
        # Apply noise: R_noisy = R_base @ R_noise (post-multiply for noise in body frame)
        noisy_R = R_base @ noise_R
        noisy_rotations.append(noisy_R)

    print(f"Generated {len(noisy_rotations)} noisy rotation matrices.")
    
    # Smooth the rotations using Moving Geodesic Average
    window_size = 5 # Must be odd
    smoothed_rotations_geo = smooth_rotations_geodesic(noisy_rotations, window_size)

    print(f"Smoothed {len(smoothed_rotations_geo)} rotation matrices using Geodesic Average.")

    # --- Verification (Optional - Visualizing or Comparing) ---
    # You would typically plot Euler angles extracted from these matrices
    # to see the smoothing effect.
    
    # Example: Extracting pitch from original, noisy, and smoothed rotations
    def extract_pitch(R):
        # Assuming Z-Y-X Euler angles (psi, theta, phi)
        # pitch (theta) = asin(-R[2,0])
        # Need to handle asin domain and quadrant properly for full range.
        # This is a simplified extraction and can have issues.
        theta = -R[2,0]
        # Clip to ensure valid input for asin due to float precision
        theta = np.clip(theta, -1.0, 1.0) 
        return math.degrees(math.asin(theta))

    pitches_base = [extract_pitch(R) for R in base_rotations]
    pitches_noisy = [extract_pitch(R) for R in noisy_rotations]
    pitches_smoothed_geo = [extract_pitch(R) for R in smoothed_rotations_geo]

    try:
        import matplotlib.pyplot as plt

        plt.figure(figsize=(12, 6))
        plt.plot(pitches_base, label='Base Pitch (True)', linestyle='--', alpha=0.7)
        plt.plot(pitches_noisy, label='Noisy Pitch', alpha=0.5)
        plt.plot(pitches_smoothed_geo, label=f'Smoothed Pitch (Geodesic Avg, Window={window_size})')
        plt.title('Pitch Angle Smoothing Comparison')
        plt.xlabel('Frame Number')
        plt.ylabel('Pitch Angle (degrees)')
        plt.legend()
        plt.grid(True)
        plt.show()

    except ImportError:
        print("\nMatplotlib not found. Skipping plot. Install it with: pip install matplotlib")