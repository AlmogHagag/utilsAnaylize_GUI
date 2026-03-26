import rasterio
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import scipy.io
# Path to the height map
heightmap_path = r'C:\Users\Almog\OneDrive - Israel Aerospace Industries\Documents\Almog\data\Maps\session_2026-01-04_08-39-03_320.mat'

# Read the height map from .mat file
mat_contents = scipy.io.loadmat(heightmap_path)
# Find the height map variable (assume it's the largest 2D array)
height_data = None
for key, value in mat_contents.items():
    if isinstance(value, np.ndarray) and value.ndim == 2:
        if height_data is None or value.size > height_data.size:
            height_data = value.astype(np.float64)

if height_data is None:
    raise ValueError('No 2D height map found in the .mat file.')

# Show the height map in color
plt.figure(figsize=(10, 8))
plt.imshow(height_data, cmap='terrain')
plt.colorbar(label='Height')
plt.title('Height Map (Color)')
plt.xlabel('X')
plt.ylabel('Y')
plt.show()

# 3D surface plot
fig = plt.figure(figsize=(12, 10))
ax = fig.add_subplot(111, projection='3d')
X = np.arange(height_data.shape[1])
Y = np.arange(height_data.shape[0])
X, Y = np.meshgrid(X, Y)
ax.plot_surface(X, Y, height_data, cmap='terrain', linewidth=0, antialiased=False)
ax.set_title('Height Map Surface')
ax.set_xlabel('X')
ax.set_ylabel('Y')
ax.set_zlabel('Height')
plt.show()


