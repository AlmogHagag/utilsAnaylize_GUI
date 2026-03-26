import cv2
import os
import glob
import subprocess
import numpy as np

# run before 
# C:\Users\Almog\Documents\code\utilsAnaylize_GUI\scripts\scripy2CreateMovies2ppt\createVideoOrthoTrajec_frames copy.py

# --- Paths ---
path_15     = r"C:\Users\Almog\OneDrive - Israel Aerospace Industries\Documents\Almog\data\session_2026-01-04_08-39-03_320\trajectories\trajec0002\results\16.3"  # createVideoOrthoTrajec_frames.py
path_filter = r"C:\Users\Almog\OneDrive - Israel Aerospace Industries\Documents\Almog\data\session_2026-01-04_08-39-03_320\trajectories\trajec0002\results\usePastFilter"
output_dir  = r"C:\Users\Almog\OneDrive - Israel Aerospace Industries\Documents\Almog\data\session_2026-01-04_08-39-03_320\trajectories\trajec0002\results\combined_frames"
output_video= r"C:\Users\Almog\OneDrive - Israel Aerospace Industries\Documents\Almog\data\session_2026-01-04_08-39-03_320\trajectories\trajec0002\results\combined_video.mp4"

os.makedirs(output_dir, exist_ok=True)

# --- 15.3 frames: 00000.png ... 00639.png ---
frames_15 = sorted(glob.glob(os.path.join(path_15, '*.png')))[:640]

# --- usePastFilter: every 10 (files jump by 5, so take every 2nd), start from 000310 ---
all_filter   = sorted(glob.glob(os.path.join(path_filter, '*_Final.png')))
filter_step10 = all_filter# filter_step10 = [
#     f for f in all_filter
#     if int(os.path.basename(f).split('_')[0]) % 10 == 0
#     and int(os.path.basename(f).split('_')[0]) >= 310
# ]
filter_step10 = filter_step10[:514]

n = min(len(frames_15), len(filter_step10))
print(f"15.3 frames     : {len(frames_15)}")
print(f"usePastFilter   : {len(filter_step10)}")
print(f"Pairs to process: {n}")

for i in range(n):
    img_15     = cv2.imread(frames_15[i])
    img_filter = cv2.imread(filter_step10[i])

    if img_15 is None or img_filter is None:
        print(f"WARNING: could not read frame {i}, skipping")
        continue
    # img_filter = img_filter[357:1625,:,:]
    # rotate 15.3 frame 90 degrees clockwise
    img_15_rot = cv2.rotate(img_15, cv2.ROTATE_90_CLOCKWISE)
    if i == 0:
        import matplotlib.pyplot as plt
        plt.figure(figsize=(6, 6))
        plt.imshow(cv2.cvtColor(img_filter[357:1625,:,:], cv2.COLOR_BGR2RGB))
        plt.title("img_15_rot")
        plt.axis("off")
        plt.show()

        plt.figure(figsize=(6, 6))
        plt.imshow(cv2.cvtColor(img_15_rot, cv2.COLOR_BGR2RGB))
        plt.title("img_15_rot")
        plt.axis("off")
        plt.show()

    img_15_rot = img_15_rot[200:-200, 200:-200,:]
    # resize rotated frame to match width of filter frame
    h_f, w_f   = img_filter.shape[:2]
    h_r, w_r   = img_15_rot.shape[:2]
    scale       = w_f / w_r
    img_15_resized = cv2.resize(img_15_rot, (w_f, int(h_r * scale)))

    # vertical concatenation: 15.3 on top, usePastFilter on bottom
    combined = np.vstack([img_15_resized, img_filter])

    cv2.imwrite(os.path.join(output_dir, f'{i:05d}.png'), combined)
    print(f'  {i+1}/{n}  |  {os.path.basename(frames_15[i])}  +  {os.path.basename(filter_step10[i])}', end='\r')

print(f'\nFrames saved to: {output_dir}')

# --- create video with ffmpeg ---
cmd = [
    'ffmpeg', '-y',
    '-r', '10',
    '-i', os.path.join(output_dir, '%05d.png'),
    '-vf', 'pad=ceil(iw/2)*2:ceil(ih/2)*2',
    '-c:v', 'libx264',
    '-pix_fmt', 'yuv420p',
    output_video
]
print('\nRunning ffmpeg...')
subprocess.run(cmd)
print(f'Video saved to: {output_video}')
