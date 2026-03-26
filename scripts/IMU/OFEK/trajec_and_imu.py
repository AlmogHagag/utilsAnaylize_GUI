import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from ahrs.filters import Madgwick          # pip install ahrs
from scipy.spatial.transform import Rotation
from scipy.signal import butter, filtfilt
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pyproj import Transformer          # pip install pyproj
# ============================================================
# CONFIG
# ============================================================
root = 'C:/Users/Almog/OneDrive - Israel Aerospace Industries/Documents/Almog/data/ofek/CFT_4_1_2026/session_2026-01-04_08-56-32_107/'
# root = 'C:/Users/Almog/OneDrive - Israel Aerospace Industries/Documents/Almog/data/ofek/CFT_4_1_2026/session_2026-01-04_14-47-20_309/'

IMU_PATH    = root + 'imu.csv'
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
# LOW-PASS FILTER  accel & mag  (NOT gyro — phase lag breaks integration)
# ============================================================
CUTOFF_HZ = 10                                          # cutoff frequency [Hz]
b, a = butter(4, Wn=CUTOFF_HZ / (FS / 2), btype='low')
accel = filtfilt(b, a, accel, axis=0)
mag   = filtfilt(b, a, mag,   axis=0)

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
heading_mag = np.rad2deg(np.unwrap(np.arctan2(fwd_E, fwd_N)))
heading_geo = heading_mag - MAG_DEC_DEG

# pitch (nose up/down) and roll (bank)
pitch = np.rad2deg(np.arcsin(np.clip(fwd_U, -1.0, 1.0)))
roll  = np.rad2deg(np.unwrap(np.arctan2(R_all[:, 2, 1], R_all[:, 2, 2])))

# ============================================================
# PLOT
# ============================================================
t = np.arange(len(Q)) / FS

fig, axes = plt.subplots(4, 1, figsize=(12, 7), sharex=True, num=8)
axes[0].plot(t, heading_geo)
axes[0].set_ylabel('Heading [°]')
axes[0].set_title('IMU Angles — Madgwick (ahrs) — UTM Israel Zone 36 ENU')
axes[0].grid(True)
axes[0].set_xlabel('Time [s]')
axes[0].set_xticks(np.arange(0, t[-1], 70))
axes[0].tick_params(labelbottom=True)  # Add this line

axes[1].plot(t, pitch)
axes[1].set_ylabel('Pitch [°]')
axes[1].grid(True)
axes[1].set_xlabel('Time [s]')
axes[1].set_xticks(np.arange(0, t[-1], 70))
axes[1].tick_params(labelbottom=True)  # Add this line

axes[2].plot(t, roll)
axes[2].set_ylabel('Roll [°]')
axes[2].set_xlabel('Time [s]')
axes[2].grid(True)
axes[2].set_xticks(np.arange(0, t[-1], 70))
axes[2].tick_params(labelbottom=True)  # Add this line

# Don't forget axes[3] if you have a 4th subplot

plt.tight_layout()
# plt.show()

'''-----------------------------------------------------'''
# ============================================================
# LOAD
# ============================================================
GPS_PATH = root + 'gps.csv'
data = pd.read_csv(GPS_PATH)

# ============================================================
# LAT/LON  →  UTM Zone 36N  (EPSG:32636)
# ============================================================
transformer = Transformer.from_crs("EPSG:4326", "EPSG:32636", always_xy=True)
easting, northing = transformer.transform(data['longitude'].values,
                                          data['latitude'].values)

# local origin at first point (cleaner axis labels)
E0, N0 = easting[0], northing[0]
E = easting - E0
N = northing - N0

alt = data['altitude'].values
spd = data['speed'].values
t   = data['timestamp'].values - data['timestamp'].values[0]   # seconds from start
heading_gps = data['heading'].values

# ============================================================
# PLOT
# ============================================================
fig, axes = plt.subplots(1, 3, figsize=(14, 6), num=9)

# --- top-down trajectory, colored by altitude ---
sc = axes[0].scatter(E, N, c=alt, cmap='viridis', s=10, zorder=2)
axes[0].plot(E, N, 'k-', lw=0.5, alpha=0.3, zorder=1)
axes[0].plot(E[0],  N[0],  'go', ms=10, label='start')
axes[0].plot(E[-1], N[-1], 'rs', ms=10, label='end')
axes[0].set_xlabel('East  [m]')
axes[0].set_ylabel('North [m]')
axes[0].set_title('GPS Trajectory — UTM Zone 36N')
axes[0].set_aspect('equal')
axes[0].legend()
fig.colorbar(sc, ax=axes[0], label='Altitude [m]')
# --- add time annotations at regular intervals ---
step = max(1, len(t) // 10)  # annotate ~10 points
for i in range(0, len(t), step):
    axes[0].annotate(f'{t[i]:.1f}s', 
                    xy=(E[i], N[i]), 
                    xytext=(5, 5), 
                    textcoords='offset points',
                    fontsize=8,
                    alpha=0.7,
                    bbox=dict(boxstyle='round,pad=0.3', facecolor='yellow', alpha=0.5))



# --- altitude & speed vs time ---
ax1 = axes[1]
ax1.plot(t, alt, 'b-', label='Altitude')
ax1.set_xlabel('Time [s]')
ax1.set_ylabel('Altitude [m]', color='b')
ax1.tick_params(axis='y', labelcolor='b')
ax1.grid(True)

ax2 = ax1.twinx()
ax2.plot(t, spd, 'r-', label='Speed', alpha=0.7)
ax2.set_ylabel('Speed [m/s]', color='r')
ax2.tick_params(axis='y', labelcolor='r')

ax2 = axes[2]
ax2.plot(t, heading_gps, 'r-', label='Heading gps', alpha=0.7)
ax2.set_ylabel('Heading [°]', color='r')
ax2.tick_params(axis='y', labelcolor='r')



ax1.set_title('Altitude & Speed')
lines1, labels1 = ax1.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax1.legend(lines1 + lines2, labels1 + labels2, loc='best')





plt.tight_layout()
plt.show()
1