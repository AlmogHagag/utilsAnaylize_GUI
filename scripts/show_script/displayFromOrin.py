"""
displayFromOrin.py
Reads trajectory.csv from Orin every 0.5s and plots pos_x, pos_y on ortho image.

Run:
    python displayFromOrin.py

Requirements:
    pip install paramiko opencv-python pandas tifffile
"""

import time
import numpy as np
import cv2
import pandas as pd
import paramiko
from io import StringIO

# --- SSH connection settings ---
HOST     = "192.168.55.1"
USERNAME = "nvidia"
PASSWORD = "nvidia"       # change if different
CSV_PATH = "/home/nvidia/git/sky_anchor_ros_ws/data/trajec0001/results/trajectory.csv"

# --- Ortho image (local) ---
ORTHO_PATH   = r"C:\Users\Almog\OneDrive - Israel Aerospace Industries\Documents\Almog\data\session_2026-01-04_15-02-09_376\trajectories\trajec0001\ortho\ortho_trajec0001.tif"
FRAMES_PATH  = r"C:\Users\Almog\OneDrive - Israel Aerospace Industries\Documents\Almog\data\session_2026-01-04_15-02-09_376\trajectories\trajec0001\frames"
DISPLAY_SCALE = 0.15   # scale down ortho for display (adjust if too large/small)
FRAME_SCALE   = 0.4    # scale down nav frame for display
WIN_FRAME     = "Nav Frame"

POLL_SEC   = 0.5
WIN_NAME   = "Trajectory on Ortho (press Q to quit)"
DOT_RADIUS = 8
DOT_COLOR  = (255, 0, 0)   # red (BGR)
LAST_COLOR = (255, 0, 0)   # green — latest point
FRAME_COLOR = (0, 165, 255)   # orange — latest point

LINE_COLOR = (100, 100, 255)


def load_ortho(path, scale):
    print(f"Loading ortho: {path}")
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        # try tifffile for multi-page / 16-bit tiffs
        import tifffile
        raw = tifffile.imread(path)
        if raw.ndim == 2:
            raw = cv2.cvtColor((raw / raw.max() * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
        elif raw.shape[2] == 4:
            raw = cv2.cvtColor(raw[:, :, :3].astype(np.uint8), cv2.COLOR_RGB2BGR)
        else:
            raw = (raw / raw.max() * 255).astype(np.uint8)
        img = raw
    h, w = img.shape[:2]
    img_small = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    print(f"Ortho loaded: original {w}x{h}  display {img_small.shape[1]}x{img_small.shape[0]}")
    return img, img_small


def read_csv_over_ssh(sftp):
    with sftp.open(CSV_PATH, 'r') as f:
        content = f.read().decode('utf-8')
    return pd.read_csv(StringIO(content))


def draw_trajectory(ortho_display, scale, df):
    canvas = ortho_display.copy()
    if df.empty:
        return canvas

    xs = df['pos_x'].values.astype(float)
    ys = df['pos_y'].values.astype(float)

    # pos_x, pos_y are pixel coords on the full ortho — scale to display size
    pts = [(int(x * scale), int(y * scale)) for x, y in zip(xs, ys)]

    # clamp to canvas bounds
    h_d, w_d = canvas.shape[:2]
    pts = [(max(0, min(w_d-1, p[0])), max(0, min(h_d-1, p[1]))) for p in pts]

    # draw connecting lines
    for i in range(1, len(pts)):
        cv2.line(canvas, pts[i-1], pts[i], LINE_COLOR, 1)

    # draw all dots
    for pt in pts:
        cv2.circle(canvas, pt, DOT_RADIUS, DOT_COLOR, -1)

    # latest point in green
    cv2.circle(canvas, pts[-1], DOT_RADIUS + 4, LAST_COLOR, -1)
    # label = f"frame: {df['frame'].iloc[-1]}  px=({int(xs[-1])}, {int(ys[-1])})"
    label = f"Frame: {df['frame'].iloc[-1]} "

    cv2.putText(canvas, label, (10, 250),
                cv2.FONT_HERSHEY_SIMPLEX, 5, FRAME_COLOR, 7)
    
    # cv2.putText(canvas, f"N={len(df)} points", (100, 300),
                # cv2.FONT_HERSHEY_SIMPLEX, 5, (255, 255, 255), 4)

    return canvas


def show_frame(frame_name):
    """Load and display the nav frame corresponding to the latest CSV entry."""
    import os
    # frame column is like '001002.tif' — find it in FRAMES_PATH
    frame_path = os.path.join(FRAMES_PATH, frame_name)
    if not os.path.exists(frame_path):
        print(f"Frame not found: {frame_path}")
        return
    img = cv2.imread(frame_path)
    if img is None:
        return
    h, w = img.shape[:2]
    img_small = cv2.resize(img, (int(w * FRAME_SCALE), int(h * FRAME_SCALE)))
    cv2.imshow(WIN_FRAME, img_small)


def main():
    # load ortho once
    _, ortho_display = load_ortho(ORTHO_PATH, DISPLAY_SCALE)

    print(f"Connecting to {HOST} ...")
    client = paramiko.SSHClient()
    client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    client.connect(HOST, username=USERNAME, password=PASSWORD)
    sftp = client.open_sftp()
    print("Connected. Reading trajectory...")

    cv2.namedWindow(WIN_NAME, cv2.WINDOW_NORMAL)
    cv2.namedWindow(WIN_FRAME, cv2.WINDOW_NORMAL)
    h_d, w_d = ortho_display.shape[:2]
    cv2.resizeWindow(WIN_NAME, min(w_d, 1400), min(h_d, 900))

    df_prev = pd.DataFrame()
    last_frame = None

    try:
        while True:
            t0 = time.time()
            try:
                df = read_csv_over_ssh(sftp)
            except Exception as e:
                print(f"Read error: {e}")
                df = df_prev

            if not df.equals(df_prev):
                canvas = draw_trajectory(ortho_display, DISPLAY_SCALE, df)
                cv2.imshow(WIN_NAME, canvas)
                df_prev = df

                # show latest frame
                current_frame = df['frame'].iloc[-1]
                if current_frame != last_frame:
                    show_frame(current_frame)
                    last_frame = current_frame

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q') or key == 27:
                break

            elapsed = time.time() - t0
            time.sleep(max(0, POLL_SEC - elapsed))

    finally:
        sftp.close()
        client.close()
        cv2.destroyAllWindows()
        print("Done.")


if __name__ == "__main__":
    main()
