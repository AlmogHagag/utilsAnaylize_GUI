import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from ahrs.filters import Madgwick          # pip install ahrs
from scipy.spatial.transform import Rotation

# ============================================================
# CONFIG
# ============================================================
IMU_PATH    = 'C:/Users/Almog/OneDrive - Israel Aerospace Industries/Documents/Almog/data/ofek/CFT_4_1_2026/session_2026-01-04_08-56-32_107/imu.csv'
FS          = 100      # sampling frequency [Hz]
BETA        = 0.1      # Madgwick gain  (lower → trusts gyro more)

# Magnetic declination Israel Zone 36 (~2026)
# update for your exact location: https://www.ngdc.noaa.gov/geomag/WMM/
MAG_DEC_DEG = 2.8      # degrees East

# ============================================================
# LOAD
# ============================================================
data  = pd.read_csv(IMU_PATH)
accel = data[['accel_x', 'accel_y', 'accel_z']].values   # m/s²
gyro  = data[['gyro_x',  'gyro_y',  'gyro_z']].values    # rad/s
mag   = data[['mag_x',   'mag_y',   'mag_z']].values

# ============================================================
# MADGWICK FILTER
# ============================================================
madgwick = Madgwick(frequency=FS, beta=BETA, gyr=gyro, acc=accel, mag=mag)
Q = madgwick.Q
# Q (N, 4)  quaternion [w, x, y, z]  body → Earth

# ============================================================
# ROTATION MATRIX  body → ENU  (X=East, Y=North, Z=Up)
# ============================================================
# ahrs [w,x,y,z] → scipy [x,y,z,w]
Q_scipy = Q[:, [1, 2, 3, 0]]
rots    = Rotation.from_quat(Q_scipy)
R_all   = rots.as_matrix()          # (N, 3, 3)

# If ahrs internally uses NED and heading looks ~180° off,
# uncomment the next two lines to convert NED → ENU:
#   C_ned2enu = np.array([[0, 1, 0], [1, 0, 0], [0, 0, -1]], dtype=float)
#   R_all     = np.einsum('ij,njk->nik', C_ned2enu, R_all)

# ============================================================
# ANGLES   (body X = forward)
# ============================================================
# forward direction in Earth = first column of each R
fwd_E = R_all[:, 0, 0]   # East  component
fwd_N = R_all[:, 1, 0]   # North component
fwd_U = R_all[:, 2, 0]   # Up    component

# heading: magnetic then geographic  (0°=N, 90°=E)
heading_mag = np.rad2deg(np.arctan2(fwd_E, fwd_N)) % 360
heading_geo = (heading_mag - MAG_DEC_DEG) % 360

# pitch (nose up/down) and roll (bank)
pitch = np.rad2deg(np.arcsin(np.clip(fwd_U, -1.0, 1.0)))
roll  = np.rad2deg(np.arctan2(R_all[:, 2, 1], R_all[:, 2, 2]))

# ============================================================
# PLOT
# ============================================================
t = np.arange(len(Q)) / FS

fig, axes = plt.subplots(3, 1, figsize=(12, 7), sharex=True)

axes[0].plot(t, heading_geo)
axes[0].set_ylabel('Heading [°]')
axes[0].set_ylim([0, 360])
axes[0].set_title('IMU Angles — Madgwick (ahrs) — UTM Israel Zone 36 ENU')
axes[0].grid(True)

axes[1].plot(t, pitch)
axes[1].set_ylabel('Pitch [°]')
axes[1].grid(True)

axes[2].plot(t, roll)
axes[2].set_ylabel('Roll [°]')
axes[2].set_xlabel('Time [s]')
axes[2].grid(True)

plt.tight_layout()
plt.show()
