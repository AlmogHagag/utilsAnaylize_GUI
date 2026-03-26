
import numpy as np
import matplotlib.pyplot as plt
from pyproj import Proj, transform

# Input metadata
metadata = {
    "GPS Latitude": 31.8841508179,
    "GPS Longitude": 34.9879923626,
    "GPS Altitude": 9867.89,
    "Sensor Relative Azimuth Angle": 254.797153532225,  # degrees
    "Sensor Relative Elevation Angle": -61.1909616278442  # degrees
}

# Convert GPS to UTM
proj_wgs84 = Proj(proj='latlong', datum='WGS84')
proj_utm = Proj(proj='utm', zone=36, ellps='WGS84')  # Zone 36 for Israel
x, y = transform(proj_wgs84, proj_utm, metadata["GPS Longitude"], metadata["GPS Latitude"])
z = metadata["GPS Altitude"]

# Convert angles to radians
az = np.radians(metadata["Sensor Relative Azimuth Angle"])
el = np.radians(metadata["Sensor Relative Elevation Angle"])

# Direction vector of camera's optical axis
dir_vector = np.array([
    np.cos(el) * np.sin(az),
    np.cos(el) * np.cos(az),
    np.sin(el)
])

# Normalize and scale direction vector (e.g. 20 km long)
ray_length = 20000
dir_scaled = dir_vector * ray_length

# Intersect ray with ground plane (z=0)
t = -z / dir_vector[2]
ground_point = np.array([x, y, z]) + t * dir_vector

# Plot
fig = plt.figure(figsize=(10, 8))
ax = fig.add_subplot(111, projection='3d')

# Plot ground plane
xx, yy = np.meshgrid(np.linspace(x-1000, x+1000, 10), np.linspace(y-1000, y+1000, 10))
zz = np.zeros_like(xx)
ax.plot_surface(xx, yy, zz, color='gray', alpha=0.3)

# Camera position
ax.scatter(x, y, z, color='blue', label='Camera Position')

# Ground intersection
ax.scatter(*ground_point, color='red', label='Optical Axis Ground Intersection')

# Optical axis
ax.plot([x, ground_point[0]], [y, ground_point[1]], [z, ground_point[2]], 'k-', label='Optical Axis')

# Coordinate axes (East, North, Up)
axis_len = 1000
ax.quiver(x, y, z, axis_len, 0, 0, color='r', label='East')
ax.quiver(x, y, z, 0, axis_len, 0, color='g', label='North')
ax.quiver(x, y, z, 0, 0, axis_len, color='b', label='Up')

ax.set_xlabel('X (m)')
ax.set_ylabel('Y (m)')
ax.set_zlabel('Z (m)')
ax.set_title('Camera Geometry and Optical Axis')
ax.legend()
ax.view_init(elev=30, azim=210)
plt.tight_layout()
plt.show()
