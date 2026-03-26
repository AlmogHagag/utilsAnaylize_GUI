import pandas as pd
import numpy as np

root = 'C:/Users/Almog/OneDrive - Israel Aerospace Industries/Documents/Almog/data/ofek/CFT_4_1_2026/session_2026-01-04_08-56-32_107/'
imu = pd.read_csv(root + 'imu.csv')

print(f'Total IMU samples: {len(imu)}')
print(f'Duration: {(imu.systick.iloc[-1] - imu.systick.iloc[0])/1000:.1f} seconds')
print(f'Sampling rate: ~{len(imu) / ((imu.systick.iloc[-1] - imu.systick.iloc[0])/1000):.1f} Hz')

print(f'\nMagnetometer ranges:')
print(f'mag_x: {imu.mag_x.min():.2f} to {imu.mag_x.max():.2f} (range: {imu.mag_x.max() - imu.mag_x.min():.2f})')
print(f'mag_y: {imu.mag_y.min():.2f} to {imu.mag_y.max():.2f} (range: {imu.mag_y.max() - imu.mag_y.min():.2f})')
print(f'mag_z: {imu.mag_z.min():.2f} to {imu.mag_z.max():.2f} (range: {imu.mag_z.max() - imu.mag_z.min():.2f})')

# Check magnetometer magnitude variations
mag_magnitude = np.sqrt(imu.mag_x**2 + imu.mag_y**2 + imu.mag_z**2)
print(f'\nMagnetometer magnitude:')
print(f'Min: {mag_magnitude.min():.2f} µT')
print(f'Max: {mag_magnitude.max():.2f} µT')
print(f'Mean: {mag_magnitude.mean():.2f} µT')
print(f'Std: {mag_magnitude.std():.2f} µT')
print(f'Range: {mag_magnitude.max() - mag_magnitude.min():.2f} µT')

print(f'\nAccelerometer ranges (should see gravity + dynamics):')
print(f'accel_x: {imu.accel_x.min():.2f} to {imu.accel_x.max():.2f} m/s²')
print(f'accel_y: {imu.accel_y.min():.2f} to {imu.accel_y.max():.2f} m/s²')
print(f'accel_z: {imu.accel_z.min():.2f} to {imu.accel_z.max():.2f} m/s²')

# Check gyro ranges
print(f'\nGyroscope ranges (rotation rates):')
print(f'gyro_x: {imu.gyro_x.min():.2f} to {imu.gyro_x.max():.2f} °/s')
print(f'gyro_y: {imu.gyro_y.min():.2f} to {imu.gyro_y.max():.2f} °/s')
print(f'gyro_z: {imu.gyro_z.min():.2f} to {imu.gyro_z.max():.2f} °/s')
