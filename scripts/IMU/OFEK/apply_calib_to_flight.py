"""
Apply Calibration Parameters to Flight Data
============================================
This script:
1. Loads calibration parameters from calibration_parameters.json
2. Applies magnetometer calibration to new flight data
3. Runs Madgwick filter with calibrated sensors
4. Compares calculated heading with GPS
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.spatial.transform import Rotation
from ahrs.filters import Madgwick
from pyproj import Transformer
import plotly.graph_objects as go
import json
import warnings
warnings.filterwarnings('ignore')

# ============================================================
# CONFIG
# ============================================================
# Calibration parameters path (from calibration flight)
CALIB_FOLDER = 'C:/Users/Almog/OneDrive - Israel Aerospace Industries/Documents/Almog/data/ofek/CFT_4_1_2026/session_2026-01-04_08-56-32_107/'
CALIB_PARAMS_PATH = CALIB_FOLDER + 'calibration_parameters.json'

# Flight data to apply calibration to (can be different flight)
FLIGHT_FOLDER = 'C:/Users/Almog/OneDrive - Israel Aerospace Industries/Documents/Almog/data/ofek/CFT_4_1_2026/session_2026-01-04_08-56-32_107/'
FLIGHT_FOLDER = 'C:/Users/Almog/OneDrive - Israel Aerospace Industries/Documents/Almog/data/ofek/CFT_4_1_2026/session_2026-01-04_14-47-20_309/'

IMU_PATH = FLIGHT_FOLDER + 'imu.csv'
GPS_PATH = FLIGHT_FOLDER + 'gps.csv'

FS = 100  # IMU sampling frequency [Hz]
BETA = 0.1  # Madgwick gain

print("="*70)
print("Apply Calibration to Flight Data")
print("="*70)

# ============================================================
# 1. LOAD CALIBRATION PARAMETERS
# ============================================================
print("\n[1] Loading calibration parameters...")
with open(CALIB_PARAMS_PATH, 'r') as f:
    calib_params = json.load(f)

mag_offset = np.array(calib_params['magnetometer_offset'])
mag_A_inv = np.array(calib_params['magnetometer_transform'])
R_body_to_enu = np.array(calib_params['rotation_body_to_enu'])
yaw_offset_deg = calib_params['yaw_offset_deg']
yaw_scale = calib_params['yaw_linear_scale']
yaw_linear_offset = calib_params['yaw_linear_offset_deg']

print(f"  Magnetometer offset: [{mag_offset[0]:.2f}, {mag_offset[1]:.2f}, {mag_offset[2]:.2f}] µT")
print(f"  Magnetometer scale: diag([{mag_A_inv[0,0]:.3f}, {mag_A_inv[1,1]:.3f}, {mag_A_inv[2,2]:.3f}])")
print(f"  IMU yaw offset: {yaw_offset_deg:.2f}°")
print(f"  Linear heading calibration: {yaw_scale:.4f} * yaw + {yaw_linear_offset:.2f}°")

# ============================================================
# 2. LOAD FLIGHT DATA
# ============================================================
print("\n[2] Loading flight data...")
imu = pd.read_csv(IMU_PATH)
gps = pd.read_csv(GPS_PATH)

# Convert systick to seconds
imu['time'] = (imu['systick'] - imu['systick'].iloc[0]) / 1000.0
gps['time'] = gps['timestamp'] - gps['timestamp'].iloc[0]

print(f"  IMU: {len(imu)} samples @ {FS} Hz, duration: {imu['time'].iloc[-1]:.1f}s")
print(f"  GPS: {len(gps)} samples @ ~1 Hz, duration: {gps['time'].iloc[-1]:.1f}s")

# Convert GPS to UTM (Israel is in Zone 36N)
utm_zone = 36
transformer_to_utm = Transformer.from_crs("EPSG:4326", f"EPSG:326{utm_zone}", always_xy=True)
gps_utm_x, gps_utm_y = transformer_to_utm.transform(gps['longitude'].values, gps['latitude'].values)
gps['utm_x'] = gps_utm_x
gps['utm_y'] = gps_utm_y

# ============================================================
# 3. APPLY MAGNETOMETER CALIBRATION
# ============================================================
print("\n[3] Applying magnetometer calibration...")
mag_raw = imu[['mag_x', 'mag_y', 'mag_z']].values
mag_calibrated = (mag_raw - mag_offset) @ mag_A_inv.T

# Check calibration quality
mag_raw_magnitude = np.linalg.norm(mag_raw, axis=1)
mag_cal_magnitude = np.linalg.norm(mag_calibrated, axis=1)

print(f"  Raw magnitude: {mag_raw_magnitude.mean():.2f} ± {mag_raw_magnitude.std():.2f} µT")
print(f"  Calibrated magnitude: {mag_cal_magnitude.mean():.2f} ± {mag_cal_magnitude.std():.2f} µT")
print(f"  Std improvement: {mag_raw_magnitude.std() / mag_cal_magnitude.std():.2f}x")

# ============================================================
# 4. RUN MADGWICK FILTER WITH CALIBRATED DATA
# ============================================================
print("\n[4] Running Madgwick filter...")

# Prepare IMU data
accel = imu[['accel_x', 'accel_y', 'accel_z']].values
gyro = imu[['gyro_x', 'gyro_y', 'gyro_z']].values
gyro_rad = np.deg2rad(gyro)

# Initialize Madgwick filter
madgwick = Madgwick(frequency=FS, beta=BETA)

# Initial quaternion from calibrated rotation matrix
q_init = Rotation.from_matrix(R_body_to_enu).as_quat()  # [x, y, z, w]
q_init = np.roll(q_init, 1)  # Convert to [w, x, y, z] for Madgwick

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

# Convert quaternions to Euler angles
rotations = Rotation.from_quat(np.roll(quaternions, -1, axis=1))  # [w,x,y,z] → [x,y,z,w]
euler_angles = rotations.as_euler('ZYX', degrees=True)  # yaw, pitch, roll

# Extract angles and apply sign correction
yaw_raw = (-euler_angles[:, 0]) % 360  # Negate for CW compass convention
pitch = euler_angles[:, 1]
roll = euler_angles[:, 2]

# Apply linear heading calibration
yaw = (yaw_scale * yaw_raw + yaw_linear_offset) % 360

print(f"  Roll range: [{roll.min():.1f}°, {roll.max():.1f}°]")
print(f"  Pitch range: [{pitch.min():.1f}°, {pitch.max():.1f}°]")
print(f"  Yaw range: [{yaw.min():.1f}°, {yaw.max():.1f}°]")

# ============================================================
# 5. COMPARE WITH GPS HEADING
# ============================================================
print("\n[5] Comparing with GPS heading...")

# Interpolate GPS heading to IMU timestamps
gps_heading_interp = np.interp(imu['time'], gps['time'], gps['heading'])

# Calculate heading error
def heading_difference(h1, h2):
    """Calculate angular difference between headings (handling wrap-around)"""
    diff = h1 - h2
    diff = np.where(diff > 180, diff - 360, diff)
    diff = np.where(diff < -180, diff + 360, diff)
    return diff

heading_error = heading_difference(yaw, gps_heading_interp)

# Calculate statistics
heading_rmse = np.sqrt(np.mean(heading_error**2))
heading_mean_error = np.mean(heading_error)
heading_std_error = np.std(heading_error)
heading_max_error = np.max(np.abs(heading_error))

print(f"  Heading RMSE: {heading_rmse:.2f}°")
print(f"  Heading mean error: {heading_mean_error:.2f}°")
print(f"  Heading std error: {heading_std_error:.2f}°")
print(f"  Heading max error: {heading_max_error:.2f}°")

# ============================================================
# 6. PLOTTING
# ============================================================
print("\n[6] Generating plots...")

fig = plt.figure(figsize=(16, 10))
gs = fig.add_gridspec(3, 2, hspace=0.3, wspace=0.3)

# Plot 1: Magnetometer Calibration - XY plane
ax1 = fig.add_subplot(gs[0, 0])
step = max(1, len(mag_raw) // 5000)
ax1.scatter(mag_raw[::step, 0], mag_raw[::step, 1], c='r', alpha=0.4, s=2, label='Raw')
ax1.scatter(mag_calibrated[::step, 0], mag_calibrated[::step, 1], c='b', alpha=0.4, s=2, label='Calibrated')
ax1.set_xlabel('mag_x [µT]')
ax1.set_ylabel('mag_y [µT]')
ax1.set_title('Magnetometer Calibration (XY plane)')
ax1.grid(True, alpha=0.3)
ax1.legend()
ax1.axis('equal')

# Plot 2: Magnetometer Magnitude
ax2 = fig.add_subplot(gs[0, 1])
ax2.plot(imu['time'], mag_raw_magnitude, 'r-', linewidth=0.5, alpha=0.5, label='Raw')
ax2.plot(imu['time'], mag_cal_magnitude, 'b-', linewidth=0.5, alpha=0.7, label='Calibrated')
ax2.axhline(y=mag_cal_magnitude.mean(), color='b', linestyle='--', linewidth=1, alpha=0.5)
ax2.set_xlabel('Time [s]')
ax2.set_ylabel('Magnitude [µT]')
ax2.set_title(f'Magnetometer Magnitude (Std: {mag_cal_magnitude.std():.2f} µT)')
ax2.grid(True, alpha=0.3)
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

# Plot 5 & 6: Heading Comparison and Error (side by side)
ax5 = plt.subplot(gs[2, 0])
ax5.plot(imu['time'], yaw, 'b-', linewidth=0.8, alpha=0.7, label='IMU+Mag')
ax5.plot(imu['time'], gps_heading_interp, 'g-', linewidth=0.6, alpha=0.6, label='GPS (interp)')
ax5.plot(gps['time'], gps['heading'], 'r.', markersize=4, label='GPS', alpha=0.8)
ax5.set_xlabel('Time [s]')
ax5.set_ylabel('Heading [°]')
ax5.set_title(f'Heading Comparison (RMSE: {heading_rmse:.2f}°)')
ax5.grid(True, alpha=0.3)
ax5.legend()

ax6 = plt.subplot(gs[2, 1])
ax6.plot(imu['time'], heading_error, 'r-', linewidth=0.5, alpha=0.7)
ax6.axhline(y=0, color='k', linestyle='-', linewidth=1)
ax6.axhline(y=heading_mean_error, color='b', linestyle='--', linewidth=1,
           label=f'Mean: {heading_mean_error:.2f}°')
ax6.fill_between(imu['time'],
                 heading_mean_error - heading_std_error,
                 heading_mean_error + heading_std_error,
                 alpha=0.3, color='b', label=f'±1σ: {heading_std_error:.2f}°')
ax6.set_xlabel('Time [s]')
ax6.set_ylabel('Error [°]')
ax6.set_title(f'Heading Error (IMU - GPS)')
ax6.grid(True, alpha=0.3)
ax6.legend()

plt.savefig(FLIGHT_FOLDER + 'applied_calibration_results.png', dpi=150, bbox_inches='tight')
print(f"  Plot saved: {FLIGHT_FOLDER}applied_calibration_results.png")

# ============================================================
# TRAJECTORY + ROLL CORRELATION PLOT
# ============================================================
print("\n[7] Generating trajectory and roll correlation plot...")

# Interpolate roll to GPS timestamps
roll_at_gps = np.interp(gps['time'], imu['time'], roll)

# Create figure with trajectory + roll
fig_traj = plt.figure(figsize=(16, 10))
gs_traj = fig_traj.add_gridspec(2, 2, hspace=0.25, wspace=0.3, height_ratios=[1.2, 1])

# Plot 1: GPS Trajectory colored by roll
ax_traj = fig_traj.add_subplot(gs_traj[0, :])
scatter = ax_traj.scatter(gps['utm_x'], gps['utm_y'],
                          c=roll_at_gps, cmap='RdYlBu_r',
                          s=50, alpha=0.8, edgecolors='face', linewidths=0.5)
ax_traj.plot(gps['utm_x'], gps['utm_y'], 'k-', linewidth=0.5, alpha=0.3, zorder=1)

# Add start and end markers
ax_traj.scatter(gps['utm_x'].iloc[0], gps['utm_y'].iloc[0],
               c='green', s=200, marker='o', edgecolors='black', linewidths=2,
               label='Start', zorder=10)
ax_traj.scatter(gps['utm_x'].iloc[-1], gps['utm_y'].iloc[-1],
               c='red', s=200, marker='X', edgecolors='black', linewidths=2,
               label='End', zorder=10)

# Add time annotations at regular intervals
time_interval = 60  # Annotate every 60 seconds
annotation_indices = []
for t in np.arange(0, gps['time'].iloc[-1], time_interval):
    idx = np.argmin(np.abs(gps['time'] - t))
    annotation_indices.append(idx)

for idx in annotation_indices:
    ax_traj.annotate(f"{gps['time'].iloc[idx]:.0f}s",
                    xy=(gps['utm_x'].iloc[idx], gps['utm_y'].iloc[idx]),
                    xytext=(150, 15), textcoords='offset points',
                    fontsize=9, color='black',
                    bbox=dict(boxstyle='round,pad=0.3', facecolor='yellow', alpha=0.7),
                    zorder=11)

cbar = plt.colorbar(scatter, ax=ax_traj, label='Roll [°]')
ax_traj.set_xlabel('UTM Easting [m]')
ax_traj.set_ylabel('UTM Northing [m]')
ax_traj.set_title('GPS Trajectory Colored by Roll Angle (Maneuvers)')
ax_traj.grid(True, alpha=0.3)
ax_traj.legend()
ax_traj.axis('equal')

# Plot 2: Roll vs Time (full resolution)
ax_roll = fig_traj.add_subplot(gs_traj[1, 0])
ax_roll.plot(imu['time'], roll, 'b-', linewidth=0.8, alpha=0.7)
ax_roll.axhline(y=0, color='k', linestyle='--', linewidth=1, alpha=0.5)
# Highlight significant roll (maneuvers)
maneuver_threshold = 15  # degrees
maneuver_mask = np.abs(roll) > maneuver_threshold
ax_roll.fill_between(imu['time'], roll, 0, where=maneuver_mask,
                     alpha=0.3, color='red', label=f'|Roll| > {maneuver_threshold}°')
ax_roll.set_xlabel('Time [s]')
ax_roll.set_ylabel('Roll [°]')
ax_roll.set_title('Roll Angle vs Time')
ax_roll.grid(True, alpha=0.3)
ax_roll.legend()

plt.savefig(FLIGHT_FOLDER + 'trajectory_roll_analysis.png', dpi=150, bbox_inches='tight')
print(f"  Plot saved: {FLIGHT_FOLDER}trajectory_roll_analysis.png")

# ============================================================
# 3D TRAJECTORY WITH ORIENTATION
# ============================================================
print("\n[8] Generating 3D trajectory with orientation...")

# Create new figure for 3D trajectory
fig_3d = plt.figure(figsize=(14, 10))
ax_3d = fig_3d.add_subplot(111, projection='3d')

# Check if altitude data exists
if 'altitude' in gps.columns:
    gps_alt = gps['altitude'].values
else:
    # Use a flat trajectory at z=0 if no altitude
    gps_alt = np.zeros(len(gps))

# Interpolate GPS position to IMU timestamps
gps_utm_x_interp = np.interp(imu['time'], gps['time'], gps['utm_x'])
gps_utm_y_interp = np.interp(imu['time'], gps['time'], gps['utm_y'])
gps_alt_interp = np.interp(imu['time'], gps['time'], gps_alt)

# Plot the trajectory
ax_3d.plot(gps['utm_x'], gps['utm_y'], gps_alt, 'b-', linewidth=1.5, alpha=0.6, label='Trajectory')
ax_3d.scatter(gps['utm_x'].iloc[0], gps['utm_y'].iloc[0], gps_alt[0],
             c='green', s=100, marker='o', label='Start')
ax_3d.scatter(gps['utm_x'].iloc[-1], gps['utm_y'].iloc[-1], gps_alt[-1],
             c='red', s=100, marker='X', label='End')

# Add coordinate system axes at regular intervals starting from 60s
time_start = 60  # Start from 1 minute
time_interval = 20  # Every 20 seconds
axis_length = 50  # Length of coordinate axes in meters

for t in np.arange(time_start, imu['time'].iloc[-1], time_interval):
    # Find closest IMU sample
    idx = np.argmin(np.abs(imu['time'] - t))

    # Get orientation at this time
    roll_rad = np.deg2rad(roll[idx])
    pitch_rad = np.deg2rad(pitch[idx])
    yaw_rad = np.deg2rad(yaw[idx])

    # Build rotation matrix from Euler angles (ZYX order)
    R = Rotation.from_euler('ZYX', [yaw_rad, pitch_rad, roll_rad]).as_matrix()

    # Body frame axes (ENU convention)
    x_body = np.array([1, 0, 0])  # Forward (East when yaw=0)
    y_body = np.array([0, 1, 0])  # Left (North when yaw=0)
    z_body = np.array([0, 0, 1])  # Up

    # Rotate body axes to world frame
    x_world = R @ x_body * axis_length
    y_world = R @ y_body * axis_length
    z_world = R @ z_body * axis_length

    # Position at this time
    pos_x = gps_utm_x_interp[idx]
    pos_y = gps_utm_y_interp[idx]
    pos_z = gps_alt_interp[idx]

    # Draw axes using quiver (3D arrows)
    ax_3d.quiver(pos_x, pos_y, pos_z, x_world[0], x_world[1], x_world[2],
                color='red', arrow_length_ratio=0.3, linewidth=2, alpha=0.8)  # X axis - red
    ax_3d.quiver(pos_x, pos_y, pos_z, y_world[0], y_world[1], y_world[2],
                color='green', arrow_length_ratio=0.3, linewidth=2, alpha=0.8)  # Y axis - green
    ax_3d.quiver(pos_x, pos_y, pos_z, z_world[0], z_world[1], z_world[2],
                color='blue', arrow_length_ratio=0.3, linewidth=2, alpha=0.8)  # Z axis - blue

    # Add time label
    ax_3d.text(pos_x, pos_y, pos_z + axis_length*0.5, f'{t:.0f}s',
              fontsize=8, color='black',
              bbox=dict(boxstyle='round,pad=0.2', facecolor='yellow', alpha=0.6))

ax_3d.set_xlabel('UTM Easting [m]')
ax_3d.set_ylabel('UTM Northing [m]')
ax_3d.set_zlabel('Altitude [m]')
ax_3d.set_title('3D Trajectory with Body Frame Orientation (Red=X/Forward, Green=Y/Left, Blue=Z/Up)')
ax_3d.legend()

# Set equal aspect ratio for better view
max_range = np.array([
    gps['utm_x'].max() - gps['utm_x'].min(),
    gps['utm_y'].max() - gps['utm_y'].min(),
    gps_alt.max() - gps_alt.min() if gps_alt.max() > 0 else 100
]).max() / 2.0

mid_x = (gps['utm_x'].max() + gps['utm_x'].min()) * 0.5
mid_y = (gps['utm_y'].max() + gps['utm_y'].min()) * 0.5
mid_z = (gps_alt.max() + gps_alt.min()) * 0.5

ax_3d.set_xlim(mid_x - max_range, mid_x + max_range)
ax_3d.set_ylim(mid_y - max_range, mid_y + max_range)
ax_3d.set_zlim(mid_z - max_range, mid_z + max_range)

plt.savefig(FLIGHT_FOLDER + 'trajectory_3d_orientation.png', dpi=150, bbox_inches='tight')
print(f"  Plot saved: {FLIGHT_FOLDER}trajectory_3d_orientation.png")

# ============================================================
# 3D TRAJECTORY WITH ORIENTATION - PLOTLY (INTERACTIVE)
# ============================================================
print("\n[9] Generating interactive 3D trajectory with Plotly...")

# Create Plotly figure
fig_plotly = go.Figure()

# Add trajectory line
fig_plotly.add_trace(go.Scatter3d(
    x=gps['utm_x'],
    y=gps['utm_y'],
    z=gps_alt,
    mode='lines',
    line=dict(color='blue', width=3),
    name='Trajectory',
    hovertemplate='<b>Position</b><br>X: %{x:.1f} m<br>Y: %{y:.1f} m<br>Z: %{z:.1f} m<extra></extra>'
))

# Add start and end markers
fig_plotly.add_trace(go.Scatter3d(
    x=[gps['utm_x'].iloc[0]],
    y=[gps['utm_y'].iloc[0]],
    z=[gps_alt[0]],
    mode='markers',
    marker=dict(size=10, color='green'),
    name='Start'
))

fig_plotly.add_trace(go.Scatter3d(
    x=[gps['utm_x'].iloc[-1]],
    y=[gps['utm_y'].iloc[-1]],
    z=[gps_alt[-1]],
    mode='markers',
    marker=dict(size=10, color='red', symbol='x'),
    name='End'
))

# Add coordinate system axes at regular intervals
time_start = 2
time_interval = 10
axis_length = 50

for t in np.arange(time_start, imu['time'].iloc[-1], time_interval):
    idx = np.argmin(np.abs(imu['time'] - t))

    # Get orientation
    roll_rad = np.deg2rad(roll[idx])
    pitch_rad = np.deg2rad(pitch[idx])
    yaw_rad = np.deg2rad(yaw[idx])

    # Build rotation matrix
    R = Rotation.from_euler('ZYX', [yaw_rad, pitch_rad, roll_rad]).as_matrix()

    # Body frame axes
    x_body = np.array([1, 0, 0])
    y_body = np.array([0, 1, 0])
    z_body = np.array([0, 0, 1])

    # Rotate to world frame
    x_world = R @ x_body * axis_length
    y_world = R @ y_body * axis_length
    z_world = R @ z_body * axis_length

    # Position
    pos_x = gps_utm_x_interp[idx]
    pos_y = gps_utm_y_interp[idx]
    pos_z = gps_alt_interp[idx]

    # Add X axis (Forward - Red)
    fig_plotly.add_trace(go.Scatter3d(
        x=[pos_x, pos_x + x_world[0]],
        y=[pos_y, pos_y + x_world[1]],
        z=[pos_z, pos_z + x_world[2]],
        mode='lines',
        line=dict(color='red', width=4),
        showlegend=False,
        hovertemplate=f'<b>Time: {t:.0f}s</b><br>X-axis (Forward)<extra></extra>'
    ))

    # Add Y axis (Left - Green)
    fig_plotly.add_trace(go.Scatter3d(
        x=[pos_x, pos_x + y_world[0]],
        y=[pos_y, pos_y + y_world[1]],
        z=[pos_z, pos_z + y_world[2]],
        mode='lines',
        line=dict(color='green', width=4),
        showlegend=False,
        hovertemplate=f'<b>Time: {t:.0f}s</b><br>Y-axis (Left)<extra></extra>'
    ))

    # Add Z axis (Up - Blue)
    fig_plotly.add_trace(go.Scatter3d(
        x=[pos_x, pos_x + z_world[0]],
        y=[pos_y, pos_y + z_world[1]],
        z=[pos_z, pos_z + z_world[2]],
        mode='lines',
        line=dict(color='blue', width=4),
        showlegend=False,
        hovertemplate=f'<b>Time: {t:.0f}s</b><br>Z-axis (Up)<extra></extra>'
    ))

    # Add time annotation
    fig_plotly.add_trace(go.Scatter3d(
        x=[pos_x],
        y=[pos_y],
        z=[pos_z + axis_length*0.5],
        mode='text',
        text=[f'{t:.0f}s'],
        textfont=dict(size=10, color='black'),
        showlegend=False,
        hoverinfo='skip'
    ))

# Add legend entries for axes
fig_plotly.add_trace(go.Scatter3d(
    x=[None], y=[None], z=[None],
    mode='lines',
    line=dict(color='red', width=4),
    name='X-axis (Forward)'
))
fig_plotly.add_trace(go.Scatter3d(
    x=[None], y=[None], z=[None],
    mode='lines',
    line=dict(color='green', width=4),
    name='Y-axis (Left)'
))
fig_plotly.add_trace(go.Scatter3d(
    x=[None], y=[None], z=[None],
    mode='lines',
    line=dict(color='blue', width=4),
    name='Z-axis (Up)'
))

# Update layout
fig_plotly.update_layout(
    title='Interactive 3D Trajectory with Body Frame Orientation',
    scene=dict(
        xaxis_title='UTM Easting [m]',
        yaxis_title='UTM Northing [m]',
        zaxis_title='Altitude [m]',
        aspectmode='data',
        camera=dict(
            eye=dict(x=1.5, y=1.5, z=1.2)
        )
    ),
    showlegend=True,
    width=1200,
    height=800
)

# Save interactive HTML
from pathlib import Path
file_path = Path(__file__)
parent_dir = file_path.parent
html_path = parent_dir / 'trajectory_3d_interactive.html'

fig_plotly.write_html(html_path)
print(f"  Interactive plot saved: {html_path}")
print(f"  Open in browser to interact (rotate, zoom, pan)")

# ============================================================
# 10. SUMMARY
# ============================================================
print("\n" + "="*70)
print("VALIDATION SUMMARY")
print("="*70)
print(f"Magnetometer calibrated std: {mag_cal_magnitude.std():.2f} µT")
print(f"Heading RMSE vs GPS: {heading_rmse:.2f}°")
print(f"Heading mean error: {heading_mean_error:.2f}°")
print(f"Heading std error: {heading_std_error:.2f}°")
print(f"Heading max error: {heading_max_error:.2f}°")
print(f"Roll range: [{roll.min():.1f}°, {roll.max():.1f}°]")
print(f"Pitch range: [{pitch.min():.1f}°, {pitch.max():.1f}°]")
print("="*70)

plt.show()
