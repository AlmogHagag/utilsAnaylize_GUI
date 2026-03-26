import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pyproj import Transformer          # pip install pyproj

GPS_PATH = 'C:/Users/Almog/OneDrive - Israel Aerospace Industries/Documents/Almog/data/ofek/CFT_4_1_2026/session_2026-01-04_08-56-32_107/gps.csv'

# ============================================================
# LOAD
# ============================================================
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

# ============================================================
# PLOT
# ============================================================
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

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

ax1.set_title('Altitude & Speed')
lines1, labels1 = ax1.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax1.legend(lines1 + lines2, labels1 + labels2, loc='best')

plt.tight_layout()
plt.show()
