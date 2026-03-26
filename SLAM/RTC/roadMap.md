
# Work plan, Development and Collaboration Plan:

## Collaboration & Knowledge Sharing:
One day per week, an IAI engineer will visit the RTC office for a dedicated joint session with the RTC engineer, covering mentoring, knowledge transfer, and collaborative development. Code sharing will be managed via GitHub with structured code reviews and maintained documentation throughout.

## Scale Estimation — IMU & Magnetometer:

- Analyze and improve scale estimation using IMU data alone, and investigate the contribution of magnetometer integration to scale accuracy.

Scale Estimation — IAI Registration

- Analyze scale estimation performance using IAI registration position fused with IMU and magnetometer data as combined reference inputs.

- More scenes to analyze – identify further issues/limitations.

- Fisheye camera calibration:
    - Sensitivity analysis
    - Procedure TBD

## IMU

- Better usage, scale estimation only from imu, gravity direction estimation.
- Online spatial calibration.
- Analyze error angles estimation, e.g., roll and pitch estimation from gravity direction.
- Test & Analyze more IMU sensors.

## Magnetometer

- Better usage, e.g., for yaw estimation.
- Analyze error yaw estimation from magnetometer.

- Analyze and improve SLAM robustness.
- Hyper parameter tuning on many scenes.
- Develop a confidence measure, covariance on position and orientation (to be used by the fusion)

## Towards productization:

- Run on dedicated HW
- Optimization
    - Algorithmic aspects
    - Runtime issues
