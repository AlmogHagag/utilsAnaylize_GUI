import numpy as np

# Ellipse parameters
center_x, center_y = 111, 229
axes_length_x, axes_length_y = 35, 74
angle_degrees = 209.56903617453335
point_x, point_y = 89.73151573926002, 256.7966108950472

# Convert angle to radians
angle_radians = np.deg2rad(angle_degrees)

# Compute ellipse coefficients
cos_angle = np.cos(angle_radians)
sin_angle = np.sin(angle_radians)
a_sq = axes_length_x ** 2
b_sq = axes_length_y ** 2

A = (cos_angle ** 2) / a_sq + (sin_angle ** 2) / b_sq
B = (sin_angle ** 2) / a_sq + (cos_angle ** 2) / b_sq
C = 2 * cos_angle * sin_angle * (1 / a_sq - 1 / b_sq)
D = -2 * center_x * A - center_y * C
E = -2 * center_y * B - center_x * C
F = (
    A * center_x ** 2 +
    B * center_y ** 2 +
    C * center_x * center_y -
    1
)

# Check if the point satisfies the equation
result = A * point_x ** 2 + B * point_y ** 2 + C * point_x * point_y + D * point_x + E * point_y + F

# Allow for a small tolerance due to floating-point errors
tolerance = 1e-6
if abs(result) < tolerance:
    print("The point is on the ellipse.")
else:
    print("The point is NOT on the ellipse.")
