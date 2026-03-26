"""
createFoldersToRun.py

Splits a flight session into sub-trajectory folders, each covering ≤15 km.
Each folder contains: 4 session CSVs, a frames/ folder, and an ortho/ folder.
"""

import os
import json
import shutil
import numpy as np
import pandas as pd
from pyproj import Transformer
import rasterio
from rasterio.windows import from_bounds
from rasterio.warp import reproject, calculate_default_transform, Resampling


# ---------------------------------------------------------------------------
# Reading data
# ---------------------------------------------------------------------------

def read_gps_data(gps_path):
    """Read gps.csv and return a DataFrame with timestamp, latitude, longitude, etc."""
    df = pd.read_csv(gps_path)
    df.columns = df.columns.str.strip()
    return df


def read_sync_data(sync_path):
    """Read frame_gps_synchronized.csv and return a DataFrame."""
    df = pd.read_csv(sync_path)
    df.columns = df.columns.str.strip()
    return df


# ---------------------------------------------------------------------------
# Coordinate conversion
# ---------------------------------------------------------------------------

def latlon_to_utm(lat, lon, epsg_utm=32636):
    """
    Convert latitude/longitude (WGS84) arrays to UTM coordinates.
    Default UTM zone 36N (EPSG:32636) for Israel.
    Returns (utm_x, utm_y) arrays.
    """
    transformer = Transformer.from_crs("EPSG:4326", f"EPSG:{epsg_utm}", always_xy=True)
    utm_x, utm_y = transformer.transform(np.asarray(lon), np.asarray(lat))
    return utm_x, utm_y


# ---------------------------------------------------------------------------
# Trajectory splitting
# ---------------------------------------------------------------------------

def compute_cumulative_distance(utm_x, utm_y):
    """
    Compute cumulative distance (meters) along a trajectory from UTM coordinates.
    Returns an array where the first element is 0.
    """
    dx = np.diff(utm_x)
    dy = np.diff(utm_y)
    segment_dist = np.sqrt(dx ** 2 + dy ** 2)
    return np.concatenate([[0.0], np.cumsum(segment_dist)])


def split_trajectory_by_distance(gps_df, max_distance_m=15000):
    """
    Split the GPS trajectory into chunks, each covering ≤ max_distance_m meters.
    Returns a list of (start_index, end_index) tuples.
    """
    lat = gps_df['latitude'].values
    lon = gps_df['longitude'].values
    utm_x, utm_y = latlon_to_utm(lat, lon)
    cumulative = compute_cumulative_distance(utm_x, utm_y)

    chunks = []
    start_idx = 0
    chunk_start_dist = 0.0

    for i in range(1, len(cumulative)):
        if cumulative[i] - chunk_start_dist >= max_distance_m:
            chunks.append((start_idx, i))
            start_idx = i
            chunk_start_dist = cumulative[i]

    # Last chunk
    if start_idx < len(cumulative):
        chunks.append((start_idx, len(cumulative)))

    return chunks


# ---------------------------------------------------------------------------
# Ortho cropping
# ---------------------------------------------------------------------------

def get_trajectory_bbox_utm(gps_chunk_df, buffer_m=1000):
    """
    Compute a UTM bounding box around a GPS chunk, with a buffer in meters.
    Returns (min_x, min_y, max_x, max_y).
    """
    lat = gps_chunk_df['latitude'].values
    lon = gps_chunk_df['longitude'].values
    utm_x, utm_y = latlon_to_utm(lat, lon)

    return (
        np.min(utm_x) - buffer_m,
        np.min(utm_y) - buffer_m,
        np.max(utm_x) + buffer_m,
        np.max(utm_y) + buffer_m,
    )


def write_tfw(tif_path, transform):
    """
    Write a TFW (TIFF World File) alongside a GeoTIFF.
    The TFW contains 6 lines describing the georeferencing:
      Line 1: pixel width in X (meters for UTM)
      Line 2: rotation about Y axis (usually 0)
      Line 3: rotation about X axis (usually 0)
      Line 4: pixel height in Y (negative = north-up)
      Line 5: X coordinate of the center of the upper-left pixel
      Line 6: Y coordinate of the center of the upper-left pixel
    """
    a, b, c, d, e, f = (
        transform.a, transform.b, transform.c,
        transform.d, transform.e, transform.f,
    )
    tfw_path = os.path.splitext(tif_path)[0] + '.tfw'
    with open(tfw_path, 'w') as fh:
        fh.write(f"{a}\n")
        fh.write(f"{d}\n")
        fh.write(f"{b}\n")
        fh.write(f"{e}\n")
        fh.write(f"{c + a / 2}\n")
        fh.write(f"{f + e / 2}\n")


def read_tfw(tfw_path):
    """
    Read a TFW world file.
    Returns (pixel_size_x, pixel_size_y, origin_x, origin_y) where
    origin is the UTM coordinate of the CENTER of the upper-left pixel.
    pixel_size_y is negative (north-up rasters).
    """
    with open(tfw_path, 'r') as fh:
        vals = [float(line.strip()) for line in fh if line.strip()]
    # TFW line order: pixel_size_x, rot_d, rot_b, pixel_size_y, origin_x, origin_y
    return vals[0], vals[3], vals[4], vals[5]


def utm_to_pixel(utm_x, utm_y, pixel_size_x, pixel_size_y, origin_x, origin_y):
    """
    Convert UTM coordinates to pixel (col, row) using TFW geotransform.
    origin_x/y is the center of the upper-left pixel.
    """
    col = (utm_x - origin_x) / pixel_size_x
    row = (utm_y - origin_y) / pixel_size_y
    return col, row


def crop_ortho(gpkg_path, bbox_utm, output_path, utm_epsg=32636, pixel_buffer=2000,
               output_pixel_size_m=0.5888):
    """
    Crop the large ortho GPKG to a UTM bounding box and save as GeoTIFF in UTM.
    If the source CRS is not UTM, the cropped raster is reprojected to UTM.
    A .tfw world file is written alongside the output .tif.

    pixel_buffer: extra pixels to add on each side of the bounding box
                  (equivalent to largeOrtho[y1-pixel_buffer:y2+pixel_buffer, ...])
    output_pixel_size_m: output pixel size in meters (used to convert pixel_buffer → meters)
    """
    dst_crs = rasterio.crs.CRS.from_epsg(utm_epsg)

    # Expand bbox by pixel_buffer pixels on every side
    extra_m = pixel_buffer * output_pixel_size_m
    min_x = bbox_utm[0] - extra_m
    min_y = bbox_utm[1] - extra_m
    max_x = bbox_utm[2] + extra_m
    max_y = bbox_utm[3] + extra_m

    with rasterio.open(gpkg_path) as src:
        src_epsg = src.crs.to_epsg() if src.crs else None
        needs_reproject = (src_epsg is not None and src_epsg != utm_epsg)

        # Convert bbox to source CRS for the window crop
        if needs_reproject:
            to_src = Transformer.from_crs(
                f"EPSG:{utm_epsg}", f"EPSG:{src_epsg}", always_xy=True
            )
            s_min_x, s_min_y = to_src.transform(min_x, min_y)
            s_max_x, s_max_y = to_src.transform(max_x, max_y)

        else:
            s_min_x, s_min_y, s_max_x, s_max_y = min_x, min_y, max_x, max_y

        # Read cropped region in source CRS
        window = from_bounds(s_min_x, s_min_y, s_max_x, s_max_y, src.transform)
        data = src.read(window=window)
        win_transform = src.window_transform(window)

        if needs_reproject:
            # Compute the target transform and dimensions in UTM
            dst_transform, dst_width, dst_height = calculate_default_transform(
                src.crs, dst_crs,
                data.shape[2], data.shape[1],
                left=s_min_x, bottom=s_min_y, right=s_max_x, top=s_max_y,
            )
            dst_data = np.empty(
                (data.shape[0], dst_height, dst_width), dtype=data.dtype
            )
            reproject(
                source=data,
                destination=dst_data,
                src_transform=win_transform,
                src_crs=src.crs,
                dst_transform=dst_transform,
                dst_crs=dst_crs,
                resampling=Resampling.bilinear,
            )
            out_data = dst_data
            out_transform = dst_transform
            out_crs = dst_crs
        else:
            out_data = data
            out_transform = win_transform
            out_crs = src.crs

        # Write GeoTIFF
        profile = src.profile.copy()
        profile.update({
            'driver': 'GTiff',
            'height': out_data.shape[1],
            'width': out_data.shape[2],
            'transform': out_transform,
            'crs': out_crs,
        })
        with rasterio.open(output_path, 'w', **profile) as dst:
            dst.write(out_data)

    # Write TFW world file
    write_tfw(output_path, out_transform)


# ---------------------------------------------------------------------------
# Frame matching
# ---------------------------------------------------------------------------

def frame_name_to_filename(name):
    """
    Convert sync-CSV frame name to the actual TIFF filename.
    Example: 'frame0' -> 'frame_000000.tif', 'frame80' -> 'frame_000080.tif'
    """
    num = int(name.replace('frame', ''))
    return f"frame_{num:06d}.tif"


def get_frames_for_trajectory(sync_df, gps_df, start_idx, end_idx):
    """
    Find which frames belong to a trajectory chunk by matching GPS timestamp range.
    Returns a list of TIFF filenames (e.g. ['frame_000000.tif', ...]).
    """
    start_time = gps_df.iloc[start_idx]['timestamp']
    end_time = gps_df.iloc[end_idx - 1]['timestamp']

    mask = (
        (sync_df['gps_timestamp'] >= start_time) &
        (sync_df['gps_timestamp'] <= end_time)
    )
    matched = sync_df.loc[mask, 'frame_name']
    return [frame_name_to_filename(n) for n in matched]


# ---------------------------------------------------------------------------
# File / folder operations
# ---------------------------------------------------------------------------

def create_trajectory_json(sync_df, gps_df, start_idx, end_idx, output_path,
                           tfw_path=None):
    """
    Write a JSON file with the first frame's position, heading, and pixel coords.
    Uses frame_gps_synchronized to find the first frame in this trajectory chunk.
    If tfw_path is provided, the first frame's GPS is converted to pixel coordinates
    in the cropped ortho using the TFW world file.
    """
    start_time = gps_df.iloc[start_idx]['timestamp']
    end_time = gps_df.iloc[end_idx - 1]['timestamp']

    mask = (
        (sync_df['gps_timestamp'] >= start_time) &
        (sync_df['gps_timestamp'] <= end_time)
    )
    matched = sync_df.loc[mask].sort_values('gps_timestamp')

    if matched.empty:
        print(f"  Warning: no frames matched for JSON, skipping.")
        return

    first = matched.iloc[0]

    # Resolve UTM coords: use utm_x/utm_y columns if present, else convert lat/lon
    if 'utm_x' in matched.columns and 'utm_y' in matched.columns:
        first_utm_x = float(first['utm_x'])
        first_utm_y = float(first['utm_y'])
    else:
        transformer = Transformer.from_crs("EPSG:4326", "EPSG:32636", always_xy=True)
        first_utm_x, first_utm_y = transformer.transform(
            float(first['longitude']), float(first['latitude'])
        )

    info = {
        'first_frame': first['frame_name'],
        'latitude': float(first['latitude']),
        'longitude': float(first['longitude']),
        'utm_x': first_utm_x,
        'utm_y': first_utm_y,
        'altitude': float(first['altitude']),
        'heading_deg': float(first['heading']),
    }

    # Convert GPS position to pixel coords in the cropped ortho using TFW
    if tfw_path and os.path.isfile(tfw_path):
        px_size_x, px_size_y, orig_x, orig_y = read_tfw(tfw_path)
        col, row = utm_to_pixel(first_utm_x, first_utm_y, px_size_x, px_size_y, orig_x, orig_y)
        info['pixel_col'] = int(round(col))
        info['pixel_row'] = int(round(row))
    else:
        if tfw_path:
            print(f"  Warning: TFW not found at {tfw_path}, skipping pixel coords.")

    with open(output_path, 'w') as fh:
        json.dump(info, fh, indent=4)


def copy_session_files(session_dir, dest_dir):
    """Copy the 4 session CSV files to the destination folder."""
    csv_names = ['frame.csv', 'gps.csv', 'imu.csv', 'frame_gps_synchronized.csv']
    for name in csv_names:
        src = os.path.join(session_dir, name)
        if os.path.exists(src):
            shutil.copy2(src, os.path.join(dest_dir, name))
        else:
            print(f"  Warning: {src} not found, skipping.")


def copy_frames(frame_filenames, src_frames_dir, dst_frames_dir):
    """Copy a list of frame TIFF files from the source to the destination frames folder."""
    for fname in frame_filenames:
        src = os.path.join(src_frames_dir, fname)
        if os.path.exists(src):
            fname_ = fname[fname.find("_")+1:]
            shutil.copy2(src, os.path.join(dst_frames_dir, fname_))
        else:
            print(f"  Warning: {fname} not found in {src_frames_dir}")


# ---------------------------------------------------------------------------
# Main orchestrator
# ---------------------------------------------------------------------------

def create_trajectory_folders(session_dir, ortho_gpkg_path, output_dir,
                              max_distance_m=15000, buffer_m=1000):
    """
    Main entry point.
    Reads GPS data, splits the flight into ≤ max_distance_m chunks,
    and creates a trajecXXXX folder for each chunk with CSV files,
    cropped ortho, and relevant frames.
    """
    gps_path = os.path.join(session_dir, 'gps.csv')
    sync_path = os.path.join(session_dir, 'frame_gps_synchronized.csv')
    frames_dir = os.path.join(session_dir, 'frames')

    gps_df = read_gps_data(gps_path)
    sync_df = read_sync_data(sync_path)

    # Split trajectory by distance
    chunks = split_trajectory_by_distance(gps_df, max_distance_m)
    print(f"Trajectory split into {len(chunks)} chunks (max {max_distance_m} m each).\n")

    os.makedirs(output_dir, exist_ok=True)

    for i, (start_idx, end_idx) in enumerate(chunks):
        folder_name = f"trajec{i + 1:04d}"
        trajec_dir = os.path.join(output_dir, folder_name)
        trajec_frames = os.path.join(trajec_dir, 'frames')
        trajec_ortho = os.path.join(trajec_dir, 'ortho')

        print(f"--- {folder_name}  (GPS rows {start_idx}–{end_idx - 1}) ---")

        os.makedirs(trajec_frames, exist_ok=True)
        os.makedirs(trajec_ortho, exist_ok=True)

        # 1. Copy CSV files
        copy_session_files(session_dir, trajec_dir)
        print(f"  Copied 4 CSV files.")

        # 2. Crop ortho
        gps_chunk = gps_df.iloc[start_idx:end_idx]
        bbox = get_trajectory_bbox_utm(gps_chunk, buffer_m=buffer_m)
        ortho_out = os.path.join(trajec_ortho, f'ortho_{folder_name}.tif')
        try:
            crop_ortho(ortho_gpkg_path, bbox, ortho_out)
            print(f"  Ortho cropped and saved.")
        except Exception as e:
            print(f"  Error cropping ortho: {e}")

        # 3. Copy relevant frames
        frame_files = get_frames_for_trajectory(sync_df, gps_df, start_idx, end_idx)
        copy_frames(frame_files, frames_dir, trajec_frames)
        print(f"  Copied {len(frame_files)} frames.")

        # 4. Write trajectory JSON (first frame position + heading + pixel coords)
        json_out = os.path.join(trajec_dir, f'{folder_name}.json')
        tfw_path = os.path.splitext(ortho_out)[0] + '.tfw'
        create_trajectory_json(sync_df, gps_df, start_idx, end_idx, json_out,
                               tfw_path=tfw_path)
        print(f"  Trajectory JSON saved.\n")

    print(f"Done — {len(chunks)} trajectory folders created in:\n  {output_dir}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == '__main__':
    
    # SESSION_DIR = (
    #     r'C:\Users\Almog\OneDrive - Israel Aerospace Industries'
    #     r'\Documents\Almog\data\session_2026-01-04_08-39-03_320'
    # )


    SESSION_DIR = (
        r'C:\Users\Almog\OneDrive - Israel Aerospace Industries'
        r'\Documents\Almog\data\session_2026-01-04_14-55-27_935'
    )

    SESSION_DIR = (
        r'C:\Users\Almog\OneDrive - Israel Aerospace Industries'
        r'\Documents\Almog\data\session_2026-01-04_15-02-09_376'
    )
    SESSION_DIR = (
        r'C:\Users\Almog\OneDrive - Israel Aerospace Industries'
        r'\Documents\Almog\data\session_2026-01-04_14-28-40_865'
    )
    SESSION_DIR = (
        r'C:\Users\Almog\OneDrive - Israel Aerospace Industries\Documents\Almog\data\session_2026-01-04_15-02-09_376'
    )
    
    ORTHO_GPKG = (
        r'C:\Users\Almog\OneDrive - Israel Aerospace Industries'
        r'\Documents\Almog\data\nav\maps\ortho_all_israel'
        r'\O_united_w84geo_Jun25_gpkg_17.gpkg'
    )
    OUTPUT_DIR = os.path.join(SESSION_DIR, 'trajectories')

    create_trajectory_folders(
        session_dir=SESSION_DIR,
        ortho_gpkg_path=ORTHO_GPKG,
        output_dir=OUTPUT_DIR,
        max_distance_m=15000,
        buffer_m=1000,
    )