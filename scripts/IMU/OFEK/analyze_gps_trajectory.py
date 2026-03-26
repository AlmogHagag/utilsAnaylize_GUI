import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Read GPS data
root = 'C:/Users/Almog/OneDrive - Israel Aerospace Industries/Documents/Almog/data/ofek/CFT_4_1_2026/session_2026-01-04_08-56-32_107/'
gps = pd.read_csv(root + 'gps.csv')

print(f'Total GPS points: {len(gps)}')
print(f'Duration: {gps.timestamp.iloc[-1] - gps.timestamp.iloc[0]:.1f} seconds ({(gps.timestamp.iloc[-1] - gps.timestamp.iloc[0])/60:.1f} minutes)')
print(f'\nSpeed range: {gps.speed.min():.1f} - {gps.speed.max():.1f} m/s')
print(f'Altitude range: {gps.altitude.min():.1f} - {gps.altitude.max():.1f} m')
print(f'Heading range: {gps.heading.min():.1f} - {gps.heading.max():.1f} degrees')
print(f'\nHeading statistics:')
print(f'Min heading: {gps.heading.min():.1f}°')
print(f'Max heading: {gps.heading.max():.1f}°')
print(f'Heading span: {gps.heading.max() - gps.heading.min():.1f}°')

# Calculate heading changes
heading_diff = np.abs(np.diff(gps.heading.values))
# Handle wrap-around (e.g., 359° to 1°)
heading_diff = np.minimum(heading_diff, 360 - heading_diff)

print(f'\nHeading change analysis:')
print(f'Max instantaneous heading change: {np.max(heading_diff):.1f}°/s')
print(f'Mean heading change: {np.mean(heading_diff):.2f}°/s')
print(f'Number of samples with >5° heading change: {np.sum(heading_diff > 5)}')
print(f'Number of samples with >10° heading change: {np.sum(heading_diff > 10)}')
print(f'Number of samples with >20° heading change: {np.sum(heading_diff > 20)}')

# Find segments with significant turns
turn_indices = np.where(heading_diff > 5)[0]
if len(turn_indices) > 0:
    print(f'\n=== TURNS DETECTED (>5°/s) ===')
    print(f'Number of turn samples: {len(turn_indices)}')

# Calculate cumulative heading change in windows
window = 10  # Look at 10-second windows
cumulative_changes = []
for i in range(len(gps) - window):
    h_start = gps.heading.iloc[i]
    h_end = gps.heading.iloc[i + window]
    # Handle wrap-around
    diff = h_end - h_start
    if diff > 180:
        diff -= 360
    elif diff < -180:
        diff += 360
    cumulative_changes.append(abs(diff))

cumulative_changes = np.array(cumulative_changes)
print(f'\n10-second window heading changes:')
print(f'Max cumulative change in 10s: {np.max(cumulative_changes):.1f}°')
print(f'Number of 10s windows with >30° change: {np.sum(cumulative_changes > 30)}')
print(f'Number of 10s windows with >60° change: {np.sum(cumulative_changes > 60)}')
print(f'Number of 10s windows with >90° change: {np.sum(cumulative_changes > 90)}')
print(f'Number of 10s windows with >120° change: {np.sum(cumulative_changes > 120)}')

# Plot trajectory and heading
fig, axes = plt.subplots(3, 1, figsize=(12, 10))

# Plot trajectory
axes[0].plot(gps.longitude, gps.latitude, 'b-', linewidth=0.5)
axes[0].scatter(gps.longitude.iloc[0], gps.latitude.iloc[0], c='g', s=100, marker='o', label='Start', zorder=5)
axes[0].scatter(gps.longitude.iloc[-1], gps.latitude.iloc[-1], c='r', s=100, marker='X', label='End', zorder=5)
axes[0].set_xlabel('Longitude [°]')
axes[0].set_ylabel('Latitude [°]')
axes[0].set_title('GPS Trajectory')
axes[0].grid(True, alpha=0.3)
axes[0].legend()
axes[0].axis('equal')

# Plot heading over time
t = gps.timestamp - gps.timestamp.iloc[0]
axes[1].plot(t, gps.heading, 'b-', linewidth=1)
axes[1].set_xlabel('Time [s]')
axes[1].set_ylabel('Heading [°]')
axes[1].set_title('Heading vs Time')
axes[1].grid(True, alpha=0.3)
axes[1].set_ylim([0, 360])

# Plot speed and altitude
ax2 = axes[2]
ax2.plot(t, gps.speed, 'b-', linewidth=1, label='Speed [m/s]')
ax2.set_xlabel('Time [s]')
ax2.set_ylabel('Speed [m/s]', color='b')
ax2.tick_params(axis='y', labelcolor='b')
ax2.grid(True, alpha=0.3)

ax3 = ax2.twinx()
ax3.plot(t, gps.altitude, 'r-', linewidth=1, label='Altitude [m]')
ax3.set_ylabel('Altitude [m]', color='r')
ax3.tick_params(axis='y', labelcolor='r')

axes[2].set_title('Speed and Altitude vs Time')

plt.tight_layout()
plt.savefig(root + 'gps_trajectory_analysis.png', dpi=150)
print(f'\nPlot saved to: {root}gps_trajectory_analysis.png')
plt.show()
