"""
generateNavJsonConfigs.py

Generates JSON configuration files for navigation runs based on existing
trajectory folders created by createFoldersToRun.py.

For each trajectory in each session:
- Reads trajectory JSON for first frame info
- Converts GPS lat/lon to UTM to pixel coordinates using ortho TFW
- Creates a navigation JSON config file with proper paths and VideoFrames range

Usage: python generateNavJsonConfigs.py
"""

import os
import sys
import json
import glob
import numpy as np
import pandas as pd
from pyproj import Transformer, datadir

# ---------------------------------------------------------------------------
# PROJ database configuration (must run before any CRS usage)
# ---------------------------------------------------------------------------

# def _configure_proj_data():
#     """Ensure pyproj can find proj.db (Windows + conda/mamba)."""
#     if os.environ.get("_PROJ_READY") == "1":
#         return

#     candidates = []

#     # explicit env first
#     for p in (os.environ.get("PROJ_DATA"), os.environ.get("PROJ_LIB")):
#         if p:
#             candidates.append(p)

#     # conda/mamba env paths
#     conda_prefix = os.environ.get("CONDA_PREFIX")
#     if conda_prefix:
#         candidates += [
#             os.path.join(conda_prefix, "Library", "share", "proj"),
#             os.path.join(conda_prefix, "share", "proj"),
#         ]

#     # fallback to current interpreter prefix
#     candidates += [
#         os.path.join(sys.prefix, "Library", "share", "proj"),
#         os.path.join(sys.prefix, "share", "proj"),
#     ]

#     for p in candidates:
#         if p and os.path.isfile(os.path.join(p, "proj.db")):
#             os.environ["PROJ_LIB"] = p
#             os.environ["PROJ_DATA"] = p
#             datadir.set_data_dir(p)
#             os.environ["_PROJ_READY"] = "1"
#             return

#     raise RuntimeError("PROJ data directory not found (proj.db missing).")

# # Configure PROJ at module load
# _configure_proj_data()

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

# Base paths - adjust these for your environment
# or r'C:\Users\OPER'
USER_BASE = 'C:/Users/Almog'
ONEDRIVE_BASE = os.path.join(USER_BASE, 'OneDrive - Israel Aerospace Industries')
CFT_SESSION_BASE = os.path.join(ONEDRIVE_BASE, 'Documents/Almog/data/')
# FRAMES_BASE = os.path.join(ONEDRIVE_BASE, 'Frames_ofek')

# Output directory for generated JSON files
OUTPUT_JSON_DIR = r'C:\Users\Almog\OneDrive - Israel Aerospace Industries\Documents\Almog\data\CFT - 4.1.2026'

# Frame margin (trim start and end frames by this amount)
FRAME_MARGIN = 100

# ---------------------------------------------------------------------------
# TFW and coordinate conversion utilities
# ---------------------------------------------------------------------------

def read_tfw(tfw_path):
    """
    Read TFW file and return parameters.
    Returns: (A, D, B, E, C, F) where:
        A = pixel width in X (meters)
        D = rotation about Y axis (usually 0)
        B = rotation about X axis (usually 0)
        E = pixel height in Y (negative = north-up)
        C = X coordinate of upper-left pixel center
        F = Y coordinate of upper-left pixel center
    """
    with open(tfw_path, 'r') as f:
        lines = f.readlines()
    A = float(lines[0].strip())
    D = float(lines[1].strip())
    B = float(lines[2].strip())
    E = float(lines[3].strip())
    C = float(lines[4].strip())
    F = float(lines[5].strip())
    return A, D, B, E, C, F


def latlon_to_utm(lat, lon, epsg_utm=32636):
    """
    Convert latitude/longitude (WGS84) to UTM coordinates.
    Default UTM zone 36N (EPSG:32636) for Israel.
    Returns (utm_x, utm_y).
    """
    # _configure_proj_data()
    transformer = Transformer.from_crs("EPSG:4326", f"EPSG:{epsg_utm}", always_xy=True)
    utm_x, utm_y = transformer.transform(lon, lat)
    return utm_x, utm_y


def utm_to_pixel(utm_x, utm_y, tfw_params):
    """
    Convert UTM coordinates to pixel coordinates using TFW parameters.
    Returns (pixel_x, pixel_y) as integers.
    """
    A, D, B, E, C, F = tfw_params
    pixel_x = (utm_x - C) / A
    pixel_y = (utm_y - F) / E
    return int(round(pixel_x)), int(round(pixel_y))


def latlon_to_pixel(lat, lon, tfw_params, epsg_utm=32636):
    """
    Convert lat/lon to pixel coordinates.
    Returns (pixel_x, pixel_y) as integers.
    """
    utm_x, utm_y = latlon_to_utm(lat, lon, epsg_utm)
    return utm_to_pixel(utm_x, utm_y, tfw_params)


# ---------------------------------------------------------------------------
# Frame utilities
# ---------------------------------------------------------------------------

def get_frame_range_from_directory(frames_dir):
    """
    Get the min and max frame numbers from a frames directory.
    Assumes frame files are named frame_NNNNNN.tif.
    Returns (min_frame, max_frame).
    """
    frame_files = glob.glob(os.path.join(frames_dir, '*.tif'))
    if not frame_files:
        return None, None
    
    frame_numbers = []
    for f in frame_files:
        basename = os.path.basename(f)
        # Extract number from frame_NNNNNN.tif
        try:
            num = int(basename.split('.')[0])
            frame_numbers.append(num)
        except ValueError:
            continue
    
    if not frame_numbers:
        return None, None
    
    return min(frame_numbers), max(frame_numbers)


def apply_frame_margin(start_frame, end_frame, margin=100):
    """
    Apply margin to frame range (trim start and end by margin).
    Returns (adjusted_start, adjusted_end).
    """
    adjusted_start = start_frame + margin
    adjusted_end = end_frame - margin
    
    # Ensure we have a valid range
    if adjusted_start >= adjusted_end:
        # If margin makes range invalid, reduce margin proportionally
        total_frames = end_frame - start_frame
        reduced_margin = total_frames // 4  # Use 25% margin on each side
        adjusted_start = start_frame + reduced_margin
        adjusted_end = end_frame - reduced_margin
    
    return adjusted_start, adjusted_end


# ---------------------------------------------------------------------------
# GPS data utilities
# ---------------------------------------------------------------------------

def read_sync_csv(sync_csv_path):
    """
    Read frame_gps_synchronized.csv and return a DataFrame.
    Columns typically include: frame_name, gps_timestamp, latitude, longitude, 
    utm_x, utm_y, altitude, heading, etc.
    """
    if not os.path.exists(sync_csv_path):
        return None
    df = pd.read_csv(sync_csv_path)
    df.columns = df.columns.str.strip()
    return df


def get_gps_for_frame(sync_df, frame_number):
    """
    Get GPS data (lat, lon, heading) for a specific frame number.
    
    Args:
        sync_df: DataFrame from frame_gps_synchronized.csv
        frame_number: Integer frame number to look up
    
    Returns:
        (latitude, longitude, heading_deg, altitude) or (None, None, None, None) if not found
    """
    if sync_df is None or sync_df.empty:
        return None, None, None, None
    
    # Build frame name (e.g., 'frame100' for frame number 100)
    frame_name = f'frame{frame_number}'
    
    # Find matching row
    match = sync_df[sync_df['frame_name'] == frame_name]
    
    if match.empty:
        # Try finding closest frame
        frame_nums = sync_df['frame_name'].apply(lambda x: int(x.replace('frame', ''))).values
        idx = np.argmin(np.abs(frame_nums - frame_number))
        match = sync_df.iloc[[idx]]
    
    if not match.empty:
        row = match.iloc[0]
        lat = row.get('latitude', None)
        lon = row.get('longitude', None)
        heading = row.get('heading', 0)
        altitude = row.get('altitude', 0)
        return lat, lon, heading, altitude
    
    return None, None, None, None


def calculate_trajectory_frame_ranges(trajectory_folders, trajectories_dir, frames_base, session_name, margin=100):
    """
    Pre-calculate frame ranges for all trajectories using trajectory JSON files.
    
    For each trajectory:
    - raw_start = first_frame from this trajectory's JSON
    - raw_end = first_frame from NEXT trajectory - 1 (if next exists)
              OR max_frame from frames directory (if last trajectory)
    
    After calculating raw ranges, apply margin:
    - start_frame = raw_start + margin
    - end_frame = raw_end - margin
    
    Args:
        trajectory_folders: List of trajectory folder names (sorted)
        trajectories_dir: Path to trajectories directory
        frames_base: Base path for frames
        session_name: Session name for building frames path
        margin: Frame margin to apply
    
    Returns:
        List of dicts with 'name', 'frames_dir', 'raw_min', 'raw_max', 'start_frame', 'end_frame'
    """
    # session_frames_dir = os.path.join(frames_base, session_name, 'frames')
    
    # First pass: read first_frame from each trajectory's JSON
    traj_data = []
    for traj_name in trajectory_folders:
        traj_dir = os.path.join(trajectories_dir, traj_name)
        traj_json_path = os.path.join(traj_dir, f'{traj_name}.json')
        traj_frames_dir = os.path.join(traj_dir, 'frames')
        


        # Determine frames directory
        if os.path.exists(traj_frames_dir) and os.listdir(traj_frames_dir):
            frames_dir = traj_frames_dir
        else:
            frames_dir = None
        
        # Read first_frame from trajectory JSON
        first_frame_num = None
        if os.path.exists(traj_json_path):
            try:
                with open(traj_json_path, 'r') as f:
                    traj_info = json.load(f)
                first_frame_str = traj_info.get('first_frame', 'frame0')
                # Extract number from 'frame0', 'frame6705', etc.
                first_frame_num = int(first_frame_str.replace('frame', ''))
            except Exception as e:
                print(f"  Warning: Could not read {traj_json_path}: {e}")
        
        traj_data.append({
            'name': traj_name,
            'frames_dir': frames_dir,
            'first_frame': first_frame_num,
            'raw_min': None,
            'raw_max': None,
            'start_frame': None,
            'end_frame': None
        })
    
    # Get max frame from session frames directory (for last trajectory's end)
    max_frame_overall = None
    session_frames_dir = traj_data[-1]['frames_dir']
    if os.path.exists(session_frames_dir):
        _, max_frame_overall = get_frame_range_from_directory(session_frames_dir)
    
    # Second pass: calculate raw_min and raw_max for each trajectory
    for i, traj in enumerate(traj_data):
        if traj['first_frame'] is None:
            continue
        
        # raw_min = first_frame from this trajectory's JSON
        traj['raw_min'] = traj['first_frame']
        
        # raw_max = first_frame from NEXT trajectory - 1, or max_frame for last trajectory
        if i < len(traj_data) - 1:
            next_traj = traj_data[i + 1]
            if next_traj['first_frame'] is not None:
                traj['raw_max'] = next_traj['first_frame'] - 1
            elif max_frame_overall is not None:
                traj['raw_max'] = max_frame_overall
        else:
            # Last trajectory - use max frame from frames directory
            if max_frame_overall is not None:
                traj['raw_max'] = max_frame_overall
            elif traj['frames_dir']:
                _, traj['raw_max'] = get_frame_range_from_directory(traj['frames_dir'])
    
    # Third pass: apply margin to get start_frame and end_frame
    for traj in traj_data:
        if traj['raw_min'] is None or traj['raw_max'] is None:
            continue
        
        # Apply margin
        traj['start_frame'] = traj['raw_min'] + margin
        traj['end_frame'] = traj['raw_max'] - margin
        
        # Ensure valid range
        if traj['start_frame'] >= traj['end_frame']:
            # Range too small, reduce margins
            total = traj['raw_max'] - traj['raw_min']
            reduced_margin = total // 4
            traj['start_frame'] = traj['raw_min'] + reduced_margin
            traj['end_frame'] = traj['raw_max'] - reduced_margin
    
    return traj_data


# ---------------------------------------------------------------------------
# JSON generation
# ---------------------------------------------------------------------------

def create_nav_json_config(session_name, trajectory_name, trajectory_dir, 
                           ortho_dir, frames_dir, sync_df,
                           start_frame, end_frame, raw_min, raw_max,
                           output_json_path):
    """
    Create a navigation JSON configuration file for a trajectory.
    
    Args:
        session_name: Name of the session (e.g., 'session_2026-01-04_15-02-09_376')
        trajectory_name: Name of the trajectory (e.g., 'trajec0001')
        trajectory_dir: Full path to trajectory directory
        ortho_dir: Full path to ortho directory containing .tif and .tfw
        frames_dir: Full path to frames directory
        sync_df: DataFrame from frame_gps_synchronized.csv for GPS lookup
        start_frame: Pre-calculated start frame (with margin already applied)
        end_frame: Pre-calculated end frame (with margin already applied)
        raw_min: Original min frame number (before margin)
        raw_max: Original max frame number (before margin)
        output_json_path: Path where to save the generated JSON config
    
    Returns:
        True if successful, False otherwise.
    """
    
    # Find ortho TIF and TFW files
    tif_files = glob.glob(os.path.join(ortho_dir, '*.tif'))
    if not tif_files:
        print(f"  Error: No TIF file found in {ortho_dir}")
        return False
    
    ortho_tif = tif_files[0]
    tfw_path = ortho_tif.replace('.tif', '.tfw')
    
    if not os.path.exists(tfw_path):
        print(f"  Error: TFW file not found: {tfw_path}")
        return False
    
    # Read TFW parameters
    try:
        tfw_params = read_tfw(tfw_path)
    except Exception as e:
        print(f"  Error reading TFW: {e}")
        return False
    
    # Get GPS position for the actual start frame from sync CSV
    start_lat, start_lon, heading_deg, altitude = get_gps_for_frame(sync_df, start_frame)
    
    if start_lat is None or start_lon is None:
        print(f"  Error: Could not get GPS data for frame {start_frame}")
        return False
    
    # Convert to pixel coordinates
    try:
        pixel_x, pixel_y = latlon_to_pixel(start_lat, start_lon, tfw_params)
        # Note: platformLocation is typically [row, col] = [y, x]
        platform_location = [pixel_y, pixel_x]
    except Exception as e:
        print(f"  Error converting coordinates: {e}")
        return False
    
    # Calculate angle (heading from GPS, or default to 0)
    angle = heading_deg if heading_deg else 0
    
    # Build the JSON configuration
    # Extract session number from session name (e.g., '376' from 'session_2026-01-04_15-02-09_376')
    session_suffix = session_name.split('_')[-1] if '_' in session_name else session_name
    ROIsizePixels = int(2*  (2 * altitude*np.tan(np.radians(95.0) / 2) ) + 100)   # Example calculation for ROI size based on FOV and height
    
    if ROIsizePixels<500:
        ROIsizePixels=500
    
    if ROIsizePixels>3000:
        ROIsizePixels=3000

    config = {
        "navSystem": "Nav",
        
        "method1": "projection",
        "method": "pnp_pixels",
        "methodCommit": "Projection/pnp/OPTIMIZATION/pnp_pixels/pnp_UTM",
        
        "navSystem_comment": "navSystem can be Nav or Finder",
        
        "OPTIMIZATION": 1,
        "height": altitude,
        
        "angleGimbalY": 0,
        "anchorStep": 10,
        "anchorStatus": 0,
        "saveModule": 1,
        "ROIsizePixels": [ROIsizePixels, ROIsizePixels],
        "degradation": 0,
        "degradationFile": "C:/Users/850503/Documents/Almog/IAIProjects/SensorModel/DegradationParameters_Moderate.json",
        "degradationFileComment": "DegradationParameters_hard.json, DegradationParameters_High, DegradationParameters_Low, DegradationParameters_Moderate",
        "saveParis": 0,
        "configReg": {"AspanFormer": 0, "loftr": 0, "RoMa": 1, "useHistory": 1, "loftrWeight": "outdoor_ds.ckpt"},
        "configRegCommit": "outdoor_ds(default), outdoor_ot, iaiDegradation, iaiNoDegradation",
        "ResizeType": {"Full": 1},
        
        # "rootPathCode": "C:/github/",
        # "jsonConfigPath": "test2024/jsonList/nav/lowFlights/generated/",
        "rootPath": frames_dir,
        
        # "rootPathVideo": f"OneDrive - Israel Aerospace Industries\\CFT - 4.1.2026\\{session_name}\\",
        # "rootPathMaps": "OneDrive - Israel Aerospace Industries\\OrthoPhoto\\CFT\\",
        
        "FOV": 0,
        "useKalman": "None",
        
        "orthoPath": ortho_dir,
        
        "dataSetPath": "dataset",
        "rootDTM": "",
        
        "slamDataPath": "NO SLAM",
        "operateSlam": 0,
        
        "framePath": frames_dir,
        "videoFileName": "",
        
        "rootSave": "/results/",
        "rootSaveResultsPickle": "pickleResults/",
        "pathSave": "/results/",
        

        
        "maskPlat": 0,

        "GEOlocationCommeit": "GEO location to open ortho photo images",
        
        "GEOlocation": [0, 0],
        "platformLocationCommit": "platform location in pixel on the ortho photo",
        
        "platformLocation": platform_location,
        
        "platformLocationComment2": f"[row, column] - converted from lat={start_lat}, lon={start_lon} for frame {start_frame}",
        
        "VideoFrames": [start_frame, end_frame],
        "VideoFramesComment": f"Original range [{raw_min}, {raw_max}] with margin applied",
        
        "angle": angle + 180.0,
        "anglecomment": "angle to the north from GPS heading",
        
        "NMatchPointsThreshold": 1500,
        "MatchComment": "Number of matched points threshold",
        
        "rescale": [2, 5],
        
        "WideCamera": "WideCameraParameters",
        
        "FOVangle": 90.21,
        "FOVangleH": 95.0,
        "FOVangleW": 76,
        "FOVanglecomment": "Camera FOV in degrees",
        
        "cameraDistortion": "fisheye_camera_calibration_3_sets_final_good.p",
        "cameraDistortionModel": "cv2.fisheye Kannala-Brandt model",
        
        "fx": 0.0,
        "fy": 0.0,
        "cx": 0.0,
        "cy": 0.0,
        "fxfycxcy": "camera intrinsic parameters for 512 frame",
        
        "Thermal": "ThermalCameraParameters",
        
        "pixelSize": 0.000012,
        
        "sessionName": session_name,
        "trajectoryName": trajectory_name,
        "generatedBy": "generateNavJsonConfigs.py"
    }
    
    # Write JSON file
    os.makedirs(os.path.dirname(output_json_path), exist_ok=True)
    with open(output_json_path, 'w') as f:
        json.dump(config, f, indent=4)
    
    print(f"  Created: {os.path.basename(output_json_path)}")
    print(f"    Platform Location: {platform_location}")
    print(f"    VideoFrames: [{start_frame}, {end_frame}]")
    print(f"    Angle: {angle}")
    
    return True


def process_session(session_dir, frames_base, output_json_dir):
    """
    Process a single session directory and generate JSON configs for all trajectories.
    
    Args:
        session_dir: Full path to session directory
        frames_base: Base path where frames are stored
        output_json_dir: Directory to save generated JSON files
    """
    session_name = os.path.basename(session_dir)
    trajectories_dir = os.path.join(session_dir, 'trajectories')
    
    if not os.path.exists(trajectories_dir):
        print(f"  No trajectories folder found in {session_dir}")
        return
    
    # Load frame_gps_synchronized.csv for GPS lookup
    sync_csv_path = os.path.join(session_dir, 'frame_gps_synchronized.csv')
    sync_df = read_sync_csv(sync_csv_path)
    
    if sync_df is None:
        print(f"  Warning: Could not load GPS sync file: {sync_csv_path}")
        print(f"  Will try to use trajectory JSON files as fallback")
    
    # List all trajectory folders
    trajectory_folders = [
        d for d in sorted(os.listdir(trajectories_dir))
        if d.startswith('trajec') and os.path.isdir(os.path.join(trajectories_dir, d))
    ]
    
    if not trajectory_folders:
        print(f"  No trajectory folders found in {trajectories_dir}")
        return
    
    print(f"\nProcessing session: {session_name}")
    print(f"  Found {len(trajectory_folders)} trajectories")
    
    # Pre-calculate frame ranges for all trajectories
    traj_ranges = calculate_trajectory_frame_ranges(
        trajectory_folders, trajectories_dir, frames_base, session_name, FRAME_MARGIN
    )
    
    # Process each trajectory with pre-calculated frame ranges
    for traj_info in traj_ranges:
        traj_name = traj_info['name']
        traj_dir = os.path.join(trajectories_dir, traj_name)
        ortho_dir = os.path.join(traj_dir, 'ortho')
        frames_dir = traj_info['frames_dir']
        
        if frames_dir is None or traj_info['start_frame'] is None:
            print(f"  Skipping {traj_name}: No valid frame range")
            continue
        
        # Output JSON path
        session_suffix = session_name.split('_')[-1] if '_' in session_name else session_name
        output_json_name = f"ofek_{session_suffix}_{traj_name}.json"
        output_json_path = os.path.join(output_json_dir, output_json_name)
        
        print(f"\n  Processing: {traj_name}")
        print(f"    Raw frames: [{traj_info['raw_min']}, {traj_info['raw_max']}]")
        print(f"    Adjusted:   [{traj_info['start_frame']}, {traj_info['end_frame']}]")
        
        success = create_nav_json_config(
            session_name=session_name,
            trajectory_name=traj_name,
            trajectory_dir=traj_dir,
            ortho_dir=ortho_dir,
            frames_dir=frames_dir,
            sync_df=sync_df,
            start_frame=traj_info['start_frame'],
            end_frame=traj_info['end_frame'],
            raw_min=traj_info['raw_min'],
            raw_max=traj_info['raw_max'],
            output_json_path=output_json_path
        )
        
        if not success:
            print(f"  Failed to create config for {traj_name}")


def main():
    """Main entry point."""
    
    # Ensure output directory exists
    os.makedirs(OUTPUT_JSON_DIR, exist_ok=True)
    
    # Find all session folders
    session_folders = [
        d for d in sorted(os.listdir(CFT_SESSION_BASE))
        if d.lower().startswith('session') and os.path.isdir(os.path.join(CFT_SESSION_BASE, d))
    ]
    
    if not session_folders:
        print(f"No session folders found in: {CFT_SESSION_BASE}")
        return
    
    print(f"Found {len(session_folders)} sessions in {CFT_SESSION_BASE}")
    print(f"Output directory: {OUTPUT_JSON_DIR}")
    FRAMES_BASE = None
    for session_name in session_folders:
        session_path = os.path.join(CFT_SESSION_BASE, session_name)
        process_session(session_path, FRAMES_BASE, OUTPUT_JSON_DIR)
    
    print(f"\n\nDone! JSON configs saved to: {OUTPUT_JSON_DIR}")


if __name__ == '__main__':
    main()