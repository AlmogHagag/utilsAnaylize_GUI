"""
IMU and Magnetometer Calibration Using GPS
==========================================
This script performs:
1. 3D ellipsoid magnetometer calibration (hard-iron + soft-iron correction)
2. IMU mounting orientation estimation using GPS
3. Sensor fusion (Madgwick filter) for attitude estimation
4. Heading comparison between GPS and calibrated IMU+Magnetometer
5. Pitch and Roll estimation and visualization
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from ahrs.filters import Madgwick
from pyproj import Transformer
import warnings
warnings.filterwarnings('ignore')

# ============================================================
# CONFIG
# ============================================================
root = 'C:/Users/Almog/OneDrive - Israel Aerospace Industries/Documents/Almog/data/ofek/CFT_4_1_2026/session_2026-01-04_08-56-32_107/'
IMU_PATH = root + 'imu.csv'
GPS_PATH = root + 'gps.csv'
FS = 100  # IMU sampling frequency [Hz]
BETA = 0.1  # Madgwick gain

# Israel is in UTM Zone 36N
utm_zone = 36
transformer_to_utm = Transformer.from_crs("EPSG:4326", f"EPSG:326{utm_zone}", always_xy=True)

print("="*70)
print("IMU & Magnetometer Calibration Using GPS")
print("="*70)

# ============================================================
# 1. LOAD DATA
# ============================================================
print("\n[1] Loading data...")
imu = pd.read_csv(IMU_PATH)
gps = pd.read_csv(GPS_PATH)

# Convert systick to seconds
imu['time'] = (imu['systick'] - imu['systick'].iloc[0]) / 1000.0
gps['time'] = gps['timestamp'] - gps['timestamp'].iloc[0]

print(f"  IMU: {len(imu)} samples @ {FS} Hz, duration: {imu['time'].iloc[-1]:.1f}s")
print(f"  GPS: {len(gps)} samples @ ~1 Hz, duration: {gps['time'].iloc[-1]:.1f}s")

# Convert GPS to UTM
gps_utm_x, gps_utm_y = transformer_to_utm.transform(gps['longitude'].values, gps['latitude'].values)
gps['utm_x'] = gps_utm_x
gps['utm_y'] = gps_utm_y

# ============================================================
# 2. MAGNETOMETER CALIBRATION - 3D ELLIPSOID FIT
# ============================================================
print("\n[2] Performing 3D magnetometer calibration...")

def ellipsoid_fit(mag_data):
    """
    Fit ellipsoid to magnetometer data using robust least-squares optimization.
    Finds hard-iron (offset) and soft-iron (scale) correction parameters.

    Returns:
        offset: 3D hard-iron bias vector
        A_inv: 3x3 soft-iron correction matrix (diagonal scale)
    """
    # Target magnitude: Earth's magnetic field strength (estimate from raw data)
    raw_magnitudes = np.linalg.norm(mag_data, axis=1)
    target_magnitude = np.median(raw_magnitudes)

    # Initial offset estimate (center of min/max bounds)
    mag_min = np.min(mag_data, axis=0)
    mag_max = np.max(mag_data, axis=0)
    offset = (mag_min + mag_max) / 2.0

    # Initial scale estimate based on axis ranges
    ranges = mag_max - mag_min
    scale = np.ones(3)
    max_range = np.max(ranges)
    if max_range > 0:
        scale = max_range / ranges  # Normalize to largest range

    # Combined parameter vector: [offset_x, offset_y, offset_z, scale_x, scale_y, scale_z]
    initial_params = np.concatenate([offset, scale])

    def residuals(params):
        """Calculate residuals for optimization"""
        offset_p = params[:3]
        scale_p = np.abs(params[3:6])  # Ensure positive scales

        # Apply offset and scale
        mag_corrected = (mag_data - offset_p) * scale_p

        # Calculate magnitude
        mag_magnitude = np.linalg.norm(mag_corrected, axis=1)

        # Residuals: difference from target magnitude
        return mag_magnitude - target_magnitude

    # Optimize using least squares with bounds to prevent degenerate solutions
    bounds = ([-100, -100, -100, 0.1, 0.1, 0.1],  # Lower bounds
              [100, 100, 100, 10.0, 10.0, 10.0])   # Upper bounds

    result = least_squares(residuals, initial_params, bounds=bounds,
                          method='trf', max_nfev=1000, ftol=1e-6)

    # Extract calibration parameters
    offset = result.x[:3]
    scale = np.abs(result.x[3:6])

    # Build diagonal transformation matrix
    A_inv = np.diag(scale)

    print(f"    Optimization success: {result.success}")
    print(f"    Scale factors: [{scale[0]:.3f}, {scale[1]:.3f}, {scale[2]:.3f}]")

    return offset, A_inv

# Extract magnetometer data
mag_raw = imu[['mag_x', 'mag_y', 'mag_z']].values

# Perform calibration
mag_offset, mag_A_inv = ellipsoid_fit(mag_raw)

# Apply calibration
mag_calibrated = (mag_raw - mag_offset) @ mag_A_inv.T

# Calculate magnitudes
mag_raw_magnitude = np.linalg.norm(mag_raw, axis=1)
mag_cal_magnitude = np.linalg.norm(mag_calibrated, axis=1)

print(f"  Magnetometer offset (hard-iron): [{mag_offset[0]:.2f}, {mag_offset[1]:.2f}, {mag_offset[2]:.2f}] µT")
print(f"  Raw magnitude: {mag_raw_magnitude.mean():.2f} ± {mag_raw_magnitude.std():.2f} µT")
print(f"  Calibrated magnitude: {mag_cal_magnitude.mean():.2f} ± {mag_cal_magnitude.std():.2f} µT")
print(f"  Magnitude std improvement: {mag_raw_magnitude.std() / mag_cal_magnitude.std():.2f}x")

# ============================================================
# 3. ESTIMATE IMU MOUNTING ORIENTATION
# ============================================================
print("\n[3] Estimating IMU mounting orientation...")

# Use steady flight segments (low acceleration variance)
accel = imu[['accel_x', 'accel_y', 'accel_z']].values
accel_magnitude = np.linalg.norm(accel, axis=1)

# Find steady segments (accel magnitude close to 9.8 m/s²)
steady_mask = np.abs(accel_magnitude - 9.8) < 1.5
steady_indices = np.where(steady_mask)[0]

if len(steady_indices) > 1000:
    # Average gravity vector in steady flight
    gravity_body = np.mean(accel[steady_indices], axis=0)
    gravity_body_norm = gravity_body / np.linalg.norm(gravity_body)

    # In ENU frame, gravity points down (negative Z)
    gravity_enu = np.array([0, 0, -1])

    # Find rotation from body to ENU using gravity alignment
    # This gives us roll and pitch
    v = np.cross(gravity_body_norm, gravity_enu)
    s = np.linalg.norm(v)
    c = np.dot(gravity_body_norm, gravity_enu)

    if s > 1e-6:
        vx = np.array([[0, -v[2], v[1]],
                       [v[2], 0, -v[0]],
                       [-v[1], v[0], 0]])
        R_gravity = np.eye(3) + vx + vx @ vx * (1 - c) / (s ** 2)
    else:
        R_gravity = np.eye(3)

    print(f"  Steady flight segments: {len(steady_indices)} samples")
    print(f"  Average gravity in body frame: [{gravity_body[0]:.2f}, {gravity_body[1]:.2f}, {gravity_body[2]:.2f}] m/s²")
else:
    print("  Warning: Not enough steady flight data, using identity rotation")
    R_gravity = np.eye(3)

# Estimate yaw offset using GPS heading
# Synchronize GPS and IMU data at turn segments
gps_heading_changes = np.abs(np.diff(gps['heading']))
gps_heading_changes = np.minimum(gps_heading_changes, 360 - gps_heading_changes)
turn_segments = np.where(gps_heading_changes > 2)[0]

if len(turn_segments) > 10:
    # Sample during turns for better heading estimation
    sample_indices = turn_segments[::max(1, len(turn_segments)//20)]  # Take ~20 samples

    yaw_offsets = []
    for gps_idx in sample_indices:
        gps_time = gps['time'].iloc[gps_idx]
        gps_heading_deg = gps['heading'].iloc[gps_idx]

        # Find closest IMU sample
        imu_idx = np.argmin(np.abs(imu['time'] - gps_time))

        # Get magnetometer reading and rotate to level frame
        mag_body = mag_calibrated[imu_idx]
        mag_level = R_gravity.T @ mag_body  # Transform to level frame

        # Calculate heading from magnetometer (in ENU frame, heading is atan2(East, North))
        mag_heading_rad = np.arctan2(mag_level[0], mag_level[1])  # East, North
        mag_heading_deg = np.degrees(mag_heading_rad) % 360

        # Calculate yaw offset
        yaw_offset = (gps_heading_deg - mag_heading_deg) % 360
        if yaw_offset > 180:
            yaw_offset -= 360

        yaw_offsets.append(yaw_offset)

    # Use median to be robust to outliers
    yaw_offset_deg = np.median(yaw_offsets)
    print(f"  Yaw offset estimate: {yaw_offset_deg:.2f}°")
    print(f"  Yaw offset std: {np.std(yaw_offsets):.2f}°")
else:
    yaw_offset_deg = 0.0
    print("  Warning: Not enough turn data for yaw estimation, using 0°")

# Build full rotation matrix: R_enu_from_body
R_yaw = Rotation.from_euler('z', yaw_offset_deg, degrees=True).as_matrix()
R_body_to_enu = R_yaw @ R_gravity.T

print(f"  IMU to ENU rotation matrix:")
print(f"    {R_body_to_enu}")

# ============================================================
# 4. SENSOR FUSION - MADGWICK FILTER
# ============================================================
print("\n[4] Running sensor fusion (Madgwick filter)...")

# Prepare IMU data
gyro = imu[['gyro_x', 'gyro_y', 'gyro_z']].values
gyro_rad = np.deg2rad(gyro)

# Initialize Madgwick filter
madgwick = Madgwick(frequency=FS, beta=BETA)

# Initial quaternion from gravity alignment
q_init = Rotation.from_matrix(R_body_to_enu).as_quat()  # [x, y, z, w]
q_init = np.roll(q_init, 1)  # Madgwick uses [w, x, y, z]

quaternions = np.zeros((len(imu), 4))
quaternions[0] = q_init

# Run filter
print(f"  Processing {len(imu)} samples...")
for i in range(1, len(imu)):
    q = madgwick.updateMARG(
        q=quaternions[i-1],
        gyr=gyro_rad[i],
        acc=accel[i],
        mag=mag_calibrated[i]
    )
    quaternions[i] = q

# Convert quaternions to Euler angles (roll, pitch, yaw in ENU frame)
rotations = Rotation.from_quat(np.roll(quaternions, -1, axis=1))  # from [w, x, y, z] to -> Convert to scipy format [x,y,z,w]
euler_angles = rotations.as_euler('ZYX', degrees=True)  # yaw, pitch, roll

# NOTE: ahrs Madgwick uses NED internally but initialized with ENU quaternion.
# This causes a sign flip: yaw_ahrs goes CCW while GPS heading goes CW.
# Fix: negate yaw to convert from CCW to CW (compass) convention.
yaw = (-euler_angles[:, 0]) % 360
pitch = euler_angles[:, 1]
roll = euler_angles[:, 2]

print(f"  Roll range: [{roll.min():.1f}°, {roll.max():.1f}°]")
print(f"  Pitch range: [{pitch.min():.1f}°, {pitch.max():.1f}°]")
print(f"  Yaw range: [{yaw.min():.1f}°, {yaw.max():.1f}°]")

# ============================================================
# 5. COMPARE HEADING WITH GPS
# ============================================================
print("\n[5] Comparing heading with GPS...")

# Interpolate GPS heading to IMU timestamps
gps_heading_interp = np.interp(imu['time'], gps['time'], gps['heading'])

# --- NEW: Linear calibration of magnetometer heading ---
# Estimate linear transformation: yaw_calibrated = a * yaw_raw + b
# to best match GPS heading

def heading_difference(h1, h2):
    """Calculate angular difference between headings (handling wrap-around)"""
    diff = h1 - h2
    diff = np.where(diff > 180, diff - 360, diff)
    diff = np.where(diff < -180, diff + 360, diff)
    return diff

def calibrate_heading_linear(yaw_raw, gps_heading, sample_rate=10):
    """
    Estimate linear calibration: yaw_cal = a * yaw_raw + b
    using least squares optimization

    Args:
        yaw_raw: Raw yaw from IMU+Mag [degrees]
        gps_heading: GPS heading [degrees]
        sample_rate: Downsample rate for faster computation

    Returns:
        a, b: Scale and offset parameters
    """
    # Downsample for faster computation (use every Nth sample)
    yaw_sampled = yaw_raw[::sample_rate]
    gps_sampled = gps_heading[::sample_rate]

    def residuals(params):
        a, b = params
        yaw_predicted = (a * yaw_sampled + b) % 360
        errors = heading_difference(yaw_predicted, gps_sampled)
        return errors

    # Initial guess: a=1 (no scale), b=0 (no offset)
    initial_params = [1.0, 0.0]

    # Optimize with bounds: a close to 1 (or -1 if mirror), b within ±180°
    result = least_squares(residuals, initial_params,
                          bounds=([-1.5, -180], [1.5, 180]),
                          method='trf', max_nfev=500)

    a, b = result.x

    # Calculate improvement metrics
    yaw_raw_errors = heading_difference(yaw_sampled, gps_sampled)
    yaw_cal_errors = residuals([a, b])

    rmse_before = np.sqrt(np.mean(yaw_raw_errors**2))
    rmse_after = np.sqrt(np.mean(yaw_cal_errors**2))

    print(f"  Linear calibration: yaw_calibrated = {a:.4f} * yaw_raw + {b:.2f}°")
    print(f"  RMSE before linear calib: {rmse_before:.2f}°")
    print(f"  RMSE after linear calib: {rmse_after:.2f}°")
    print(f"  Improvement: {rmse_before / rmse_after:.2f}x")

    return a, b

# Perform linear calibration
yaw_scale = 1
yaw_offset = 0
yaw_scale, yaw_offset = calibrate_heading_linear(yaw, gps_heading_interp, sample_rate=10)

# Apply calibration to all yaw data
yaw_raw = yaw.copy()  # Keep original for comparison
yaw = (yaw_scale * yaw + yaw_offset) % 360

# Calculate heading error (now with calibrated yaw)
heading_error = yaw - gps_heading_interp
# Handle wrap-around
heading_error = np.where(heading_error > 180, heading_error - 360, heading_error)
heading_error = np.where(heading_error < -180, heading_error + 360, heading_error)

# Calculate RMS error
heading_rmse = np.sqrt(np.mean(heading_error**2))
heading_mean_error = np.mean(heading_error)
heading_std_error = np.std(heading_error)

print(f"  Heading RMSE: {heading_rmse:.2f}°")
print(f"  Heading mean error: {heading_mean_error:.2f}°")
print(f"  Heading std error: {heading_std_error:.2f}°")

# ============================================================
# 6. PLOTTING
# ============================================================
print("\n[6] Generating plots...")

fig = plt.figure(figsize=(16, 12))
gs = fig.add_gridspec(4, 2, hspace=0.3, wspace=0.3)

# Plot 1: GPS Trajectory in UTM
ax1 = fig.add_subplot(gs[0, 0])
ax1.plot(gps['utm_x'], gps['utm_y'], 'b-', linewidth=0.5, alpha=0.7)
ax1.scatter(gps['utm_x'].iloc[0], gps['utm_y'].iloc[0], c='g', s=100, marker='o', label='Start', zorder=5)
ax1.scatter(gps['utm_x'].iloc[-1], gps['utm_y'].iloc[-1], c='r', s=100, marker='X', label='End', zorder=5)
ax1.set_xlabel('UTM Easting [m]')
ax1.set_ylabel('UTM Northing [m]')
ax1.set_title('GPS Trajectory (UTM Zone 36N)')
ax1.grid(True, alpha=0.3)
ax1.legend()
ax1.axis('equal')

# Plot 2: Magnetometer Calibration - 3D scatter
ax2 = fig.add_subplot(gs[0, 1], projection='3d')
# Downsample for visibility
step = max(1, len(mag_raw) // 5000)
ax2.scatter(mag_raw[::step, 0], mag_raw[::step, 1], mag_raw[::step, 2],
           c='r', alpha=0.3, s=1, label='Raw')
ax2.scatter(mag_calibrated[::step, 0], mag_calibrated[::step, 1], mag_calibrated[::step, 2],
           c='b', alpha=0.3, s=1, label='Calibrated')
ax2.set_xlabel('mag_x [µT]')
ax2.set_ylabel('mag_y [µT]')
ax2.set_zlabel('mag_z [µT]')
ax2.set_title('Magnetometer Calibration (3D)')
ax2.legend()

# Plot 3: Roll
ax3 = fig.add_subplot(gs[1, 0])
ax3.plot(imu['time'], roll, 'b-', linewidth=0.5)
ax3.set_xlabel('Time [s]')
ax3.set_ylabel('Roll [°]')
ax3.set_title('Roll Angle')
ax3.grid(True, alpha=0.3)
ax3.axhline(y=0, color='k', linestyle='--', alpha=0.3)

# Plot 4: Pitch
ax4 = fig.add_subplot(gs[1, 1])
ax4.plot(imu['time'], pitch, 'g-', linewidth=0.5)
ax4.set_xlabel('Time [s]')
ax4.set_ylabel('Pitch [°]')
ax4.set_title('Pitch Angle')
ax4.grid(True, alpha=0.3)
ax4.axhline(y=0, color='k', linestyle='--', alpha=0.3)



# Plot 5: Heading Comparison (unwrapped to avoid 360->0 discontinuity)
def unwrap_heading_deg(h_deg):
    """Unwrap a heading signal in degrees to be continuous (no 360/0 jumps)."""
    return np.rad2deg(np.unwrap(np.deg2rad(h_deg)))

yaw_raw_uw = unwrap_heading_deg(yaw_raw)
yaw_uw = unwrap_heading_deg(yaw)
gps_heading_uw = unwrap_heading_deg(gps['heading'].values)
# Align GPS unwrapped to start at the same level as IMU unwrapped
gps_heading_uw += (yaw_uw[0] - np.interp(imu['time'][0], gps['time'], gps_heading_uw))

ax5 = fig.add_subplot(gs[2, :])
ax5.plot(imu['time'], yaw_raw_uw, 'c-', linewidth=0.5, alpha=0.4, label='IMU+Mag (Raw)')
ax5.plot(imu['time'], yaw_uw, 'b-', linewidth=0.8, alpha=0.7, label='IMU+Mag (Calibrated)')
ax5.plot(imu['time'], gps_heading_interp, 'g-', linewidth=0.9, alpha=0.85, label='GPS Heading Interpolated')

ax5.plot(gps['time'], gps_heading_uw, 'r.', markersize=3, label='GPS', alpha=0.8)
ax5.set_xlabel('Time [s]')
ax5.set_ylabel('Heading [°] (unwrapped)')
ax5.set_title(f'Heading Comparison - Unwrapped (RMSE: {heading_rmse:.2f}°)')
ax5.grid(True, alpha=0.3)
ax5.legend()

# Plot 6: Heading Error
ax6 = fig.add_subplot(gs[3, :])
ax6.plot(imu['time'], heading_error, 'r-', linewidth=0.5, alpha=0.7)
ax6.axhline(y=0, color='k', linestyle='-', linewidth=1)
ax6.axhline(y=heading_mean_error, color='b', linestyle='--', linewidth=1,
           label=f'Mean: {heading_mean_error:.2f}°')
ax6.fill_between(imu['time'],
                 heading_mean_error - heading_std_error,
                 heading_mean_error + heading_std_error,
                 alpha=0.3, color='b', label=f'±1σ: {heading_std_error:.2f}°')
ax6.set_xlabel('Time [s]')
ax6.set_ylabel('Heading Error [°]')
ax6.set_title(f'Heading Error (IMU+Mag - GPS)')
ax6.grid(True, alpha=0.3)
ax6.legend()

plt.savefig(root + 'imu_mag_calibration_results.png', dpi=150, bbox_inches='tight')
print(f"  Plot saved: {root}imu_mag_calibration_results.png")

# ============================================================
# 7. SAVE CALIBRATION PARAMETERS
# ============================================================
print("\n[7] Saving calibration parameters...")

calib_params = {
    'magnetometer_offset': mag_offset.tolist(),
    'magnetometer_transform': mag_A_inv.tolist(),
    'rotation_body_to_enu': R_body_to_enu.tolist(),
    'yaw_offset_deg': float(yaw_offset_deg),
    'yaw_linear_scale': float(yaw_scale),
    'yaw_linear_offset_deg': float(yaw_offset),
    'heading_rmse_deg': float(heading_rmse),
    'heading_mean_error_deg': float(heading_mean_error),
    'heading_std_error_deg': float(heading_std_error)
}

import json
with open(root + 'calibration_parameters.json', 'w') as f:
    json.dump(calib_params, f, indent=2)

print(f"  Calibration parameters saved: {root}calibration_parameters.json")

# ============================================================
# 8. SUMMARY
# ============================================================
print("\n" + "="*70)
print("CALIBRATION SUMMARY")
print("="*70)
print(f"Magnetometer hard-iron offset: [{mag_offset[0]:.2f}, {mag_offset[1]:.2f}, {mag_offset[2]:.2f}] µT")
print(f"Magnetometer magnitude std improvement: {mag_raw_magnitude.std() / mag_cal_magnitude.std():.2f}x")
print(f"IMU yaw offset: {yaw_offset_deg:.2f}°")
print(f"Heading linear calibration: {yaw_scale:.4f} * yaw + {yaw_offset:.2f}°")
print(f"Heading RMSE vs GPS: {heading_rmse:.2f}°")
print(f"Roll range: [{roll.min():.1f}°, {roll.max():.1f}°]")
print(f"Pitch range: [{pitch.min():.1f}°, {pitch.max():.1f}°]")
print("="*70)

plt.show()
