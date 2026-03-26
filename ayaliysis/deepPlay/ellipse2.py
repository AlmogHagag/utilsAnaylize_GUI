import numpy as np

# Ellipse parameters
center_x, center_y = 111, 229
axes_length_x, axes_length_y = 35, 74
angle_degrees = 209.56903617453335
point_x, point_y = 89.73151573926002, 256.7966108950472

# Convert angle to radians
angle_radians = np.deg2rad(angle_degrees)

# Parametric point generation
theta = 0  # Specific angle for debugging
x_parametric = (
    center_x +
    axes_length_x * np.cos(theta) * np.cos(angle_radians) -
    axes_length_y * np.sin(theta) * np.sin(angle_radians)
)
y_parametric = (
    center_y +
    axes_length_x * np.cos(theta) * np.sin(angle_radians) +
    axes_length_y * np.sin(theta) * np.cos(angle_radians)
)
print(f"Parametric point: ({x_parametric:.6f}, {y_parametric:.6f})")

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
F = A * center_x ** 2 + B * center_y ** 2 + C * center_x * center_y - 1

# Check point validity
result_parametric = (
    A * x_parametric ** 2 +
    B * y_parametric ** 2 +
    C * x_parametric * y_parametric +
    D * x_parametric +
    E * y_parametric +
    F
)
print(f"Result from parametric point: {result_parametric:.6e}")

result_given = (
    A * point_x ** 2 +
    B * point_y ** 2 +
    C * point_x * point_y +
    D * point_x +
    E * point_y +
    F
)
print(f"Result from given point: {result_given:.6e}")
