"""
compareGPS2opt.py
Standalone script: compare optical-nav estimated trajectory
(Debug pickle files -> navLocPixel) against GPS ground truth
(frame_gps_synchronized.csv -> utm_x / utm_y).

UTM -> pixel conversion uses the .tfw file in the ortho folder.

Run from the repo root:
    python scripts/utils_test/compareGPS2opt.py
"""
import os
import sys
import pathlib
import pickle

import cv2
import numpy as np
import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
import pandas as pd

# ---------------------------------------------------------------------------
# Add repo root to sys.path so all project imports work
# ---------------------------------------------------------------------------
SCRIPT_DIR = pathlib.Path(__file__).parent.resolve()
ROOT = SCRIPT_DIR.parent.parent          # …/test2024/
sys.path.insert(0, str(ROOT))
os.chdir(str(ROOT))

from jsonList.code.selectJson import getJson

# ---------------------------------------------------------------------------
# Configuration from JSON
# ---------------------------------------------------------------------------
setUpNav              = getJson(SCRIPT_DIR)
rootPath              = setUpNav['rootPath']
dataSetPath           = rootPath + setUpNav['dataSetPath']
orthoPath             = rootPath + setUpNav['orthoPath']
rootSaveResultsPickle = dataSetPath + 'pickleResultsTrajec/'

# ---------------------------------------------------------------------------
# TFW reader  ->  coordinate-conversion helpers
# ---------------------------------------------------------------------------
def _read_tfw(ortho_dir):
    """Return (GeoLocation, mapResX, mapResY) from the first .tfw in ortho_dir.

    TFW line layout (0-based):
        0 : X pixel size  = easting  per pixel  (positive)
        3 : Y pixel size  = northing per pixel  (negative for north-up)
        4 : easting  of centre of upper-left pixel
        5 : northing of centre of upper-left pixel

    Matches the convention used by localMap.orthoCoordinatesGEO2pixel:
        GeoLocation = [northing_UL, easting_UL]
        mapResX     = TFW line 3   (Y pixel size, stored as orthoRes[0])
        mapResY     = TFW line 0   (X pixel size, stored as orthoRes[1])
    """
    tfw_files = [f for f in os.listdir(ortho_dir) if f.lower().endswith('.tfw')]
    if not tfw_files:
        raise FileNotFoundError(f'No .tfw file found in {ortho_dir}')
    with open(os.path.join(ortho_dir, tfw_files[0])) as fh:
        lines = fh.readlines()
    mapResY     = float(lines[0])   # easting  per pixel
    mapResX     = float(lines[3])   # northing per pixel (usually negative)
    easting_UL  = float(lines[4])
    northing_UL = float(lines[5])
    return [northing_UL, easting_UL], mapResX, mapResY


def utm_to_pixel(northing, easting, GeoLocation, mapResX, mapResY):
    """Convert UTM (northing, easting) -> ortho pixel [row, col]."""
    row = (northing - GeoLocation[0]) / mapResX
    col = (easting  - GeoLocation[1]) / mapResY
    return np.array([row, col], np.float32)


GeoLocation, mapResX, mapResY = _read_tfw(orthoPath)

# ---------------------------------------------------------------------------
# Load ortho image for display  (saved by navScript as ortho.p)
# ---------------------------------------------------------------------------
ortho_pickle = os.path.join(rootSaveResultsPickle, 'ortho.p')
with open(ortho_pickle, 'rb') as fh:
    ortho_ = pickle.load(fh)
ortho_img = ortho_['ortho']

# ---------------------------------------------------------------------------
# Load nav estimated positions from Debug pickle files
# ---------------------------------------------------------------------------
debug_dir = dataSetPath + '/Debug/'
debug_files = [f for f in os.listdir(debug_dir)
               if f.startswith('debug') and f.endswith('.p')]
num = np.sort(np.array([f[5:-2] for f in debug_files], dtype=np.int32))

pixelLocationList = []
frameNameList     = []
for n in num[:-1]:      # same slice as navScript: range(len(num)-1)
    with open(os.path.join(debug_dir, f'debug{n}.p'), 'rb') as fh:
        dataFrame = pickle.load(fh)
    loc = dataFrame['navLocPixel']
    if len(loc) > 0:            # skip frames with no position estimate
        pixelLocationList.append(loc)
        frameNameList.append(dataFrame['frameName'])

if not pixelLocationList:
    print('No nav estimates found in Debug folder.')
    sys.exit(1)

pixelLocationList = np.array(pixelLocationList)   # (N, 2)  [row, col]
print(f'Loaded {len(pixelLocationList)} nav estimates from Debug/')

# ---------------------------------------------------------------------------
# Load GPS data
# ---------------------------------------------------------------------------
gps_csv = os.path.join(rootPath, 'frame_gps_synchronized.csv')
if not os.path.isfile(gps_csv):
    print(f'GPS file not found: {gps_csv}')
    sys.exit(1)

gpsDF = pd.read_csv(gps_csv)
gpsDF.columns = gpsDF.columns.str.strip()

# detect frame-name column
frameCol = next(
    (c for c in ['frame_name', 'frameName', 'frame', 'fileName', 'image']
     if c in gpsDF.columns),
    None
)
if frameCol is None:
    print(f'Cannot find a frame-name column.  Available: {list(gpsDF.columns)}')
    sys.exit(1)
print(f'Using GPS column "{frameCol}" for frame matching.')

# ---------------------------------------------------------------------------
# Build  integer_index -> (northing, easting)  lookup
# Handles both CSV names like "frame80" and pickle names like "000080.tif"
# ---------------------------------------------------------------------------
def _frame_to_int(name):
    """Extract the numeric index from any frame-name variant."""
    name = os.path.splitext(str(name))[0]                  # drop .tif / .jpg
    name = name.replace('frame_', '').replace('frame', '')  # drop 'frame' prefix
    stripped = name.lstrip('0') or '0'
    try:
        return int(stripped)
    except ValueError:
        return None


gps_lookup = {}   # int_index -> (northing, easting)
for _, row in gpsDF.iterrows():
    idx = _frame_to_int(row[frameCol])
    if idx is not None:
        gps_lookup[idx] = (float(row['utm_y']), float(row['utm_x']))

# ---------------------------------------------------------------------------
# Match each nav frame to its GPS pixel position
# ---------------------------------------------------------------------------
gpsPixelList      = []
navPixelMatchList = []

for i, frameName in enumerate(frameNameList):
    idx = _frame_to_int(frameName)
    if idx is None or idx not in gps_lookup:
        continue
    northing, easting = gps_lookup[idx]
    gpsPixel = utm_to_pixel(northing, easting, GeoLocation, mapResX, mapResY)
    gpsPixelList.append(gpsPixel)
    navPixelMatchList.append(pixelLocationList[i])

if not gpsPixelList:
    print('No frames matched between nav Debug files and GPS CSV.')
    sys.exit(1)

gpsPixelArr    = np.array(gpsPixelList)        # (N, 2)  [row, col]
navPixelMatched = np.array(navPixelMatchList)   # (N, 2)  [row, col]
print(f'Matched {len(gpsPixelList)} frames.')

# ---------------------------------------------------------------------------
# Figure 98 – ortho overlay
# ---------------------------------------------------------------------------
fig, ax = plt.subplots(1, 1, num=98)
ax.imshow(cv2.cvtColor(ortho_img, cv2.COLOR_BGR2RGB))
ax.plot(pixelLocationList[:, 1], pixelLocationList[:, 0], 'r.', label='Estimated')
ax.plot(gpsPixelArr[:, 1],       gpsPixelArr[:, 0],       'b.', label='GPS')
ax.legend()
ax.set_title('Trajectory  red=estimated  blue=GPS')

# ---------------------------------------------------------------------------
# Error computation
# error_px[i] = estimated_pixel[i] - gps_pixel[i]
# mapResX / mapResY carry sign (negative for north-up Y axis)
# ---------------------------------------------------------------------------
error_px    = navPixelMatched - gpsPixelArr           # (N, 2)  [row_err, col_err]
error_m_row = error_px[:, 0] * mapResX                # north error (m)
error_m_col = error_px[:, 1] * mapResY                # east  error (m)
dist_m      = np.sqrt(error_m_row**2 + error_m_col**2)

print('\n--- GPS vs Estimated comparison ---')
print(f'Matched frames              : {len(gpsPixelList)}')
print(f'Mean pixel error [row, col] : {error_px.mean(axis=0).round(2)}')
print(f'Std  pixel error [row, col] : {error_px.std(axis=0).round(2)}')
print(f'RMS  distance  (px)         : {np.linalg.norm(error_px, axis=1).mean():.2f}')
print(f'RMS  distance  (m)          : {dist_m.mean():.2f}')

# ---------------------------------------------------------------------------
# Figure 99 – scatter error
# ---------------------------------------------------------------------------
fig_err, ax_err = plt.subplots(1, 1, num=99)
ax_err.plot(error_px[:, 1], error_px[:, 0], 'r.')
ax_err.set_xlabel('Col error (px)')
ax_err.set_ylabel('Row error (px)')
ax_err.set_title('Nav vs GPS pixel error (scatter)')
ax_err.axhline(0, color='k', ls='--')
ax_err.axvline(0, color='k', ls='--')

# ---------------------------------------------------------------------------
# Figure 100 – time-series error
# ---------------------------------------------------------------------------
fig_ts, axes_ts = plt.subplots(2, 1, num=100, sharex=True)
axes_ts[0].plot(error_m_col, 'b-')
axes_ts[0].set_ylabel('East error (m)')
axes_ts[0].axhline(0, color='k', ls='--')
axes_ts[1].plot(error_m_row, 'r-')
axes_ts[1].set_ylabel('North error (m)')
axes_ts[1].axhline(0, color='k', ls='--')
axes_ts[1].set_xlabel('Frame index')
axes_ts[0].set_title('Error vs frame index')
plt.tight_layout()

plt.show()
