"""
Plot GPS trajectory on orthophoto.

GPS data:  Applanix EO (Exterior Orientation) export
           Format: ID  TIME  EASTING  NORTHING  HEIGHT  OMEGA  PHI  KAPPA  LAT  LON
           UTM Zone 36 / WGS84
Ortho:     GeoTIFF with TFW world file
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import rasterio
from rasterio.plot import reshape_as_image
from pathlib import Path

# ─── Paths ────────────────────────────────────────────────────────────────────
GPS_FILE = (
    r"C:\Users\Almog\OneDrive - Israel Aerospace Industries\Documents\Almog"
    r"\data\ofek_11_1\Deliveries - Flight 04.01.2026-20260121T074555Z-3-001"
    r"\Deliveries - Flight 04.01.2026\eo_Mission 1.txt"
)
ORTHO_TIF = (
    r"C:\Users\Almog\OneDrive - Israel Aerospace Industries\Documents\Almog"
    r"\data\session_2026-01-04_08-39-03_320\trajectories\trajec0001\ortho"
    r"\ortho_trajec0001.tif"
)

# ─── 1. Read EO GPS file ───────────────────────────────────────────────────────
print("Reading EO GPS file …")

# Format: whitespace-delimited; header ends before first numeric data line.
# Columns: ID  TIME  EASTING  NORTHING  HEIGHT  OMEGA  PHI  KAPPA  LAT  LON
EO_COLS = ["IMG_ID", "TIME", "EASTING", "NORTHING", "HEIGHT",
           "OMEGA", "PHI", "KAPPA", "LAT", "LON"]

with open(GPS_FILE, "r") as fh:
    all_lines = fh.readlines()

# Find data start: first line where the first non-whitespace token is a number
data_start = None
for idx, raw in enumerate(all_lines):
    token = raw.strip().split()
    if token:
        try:
            float(token[0])
            data_start = idx
            break
        except ValueError:
            continue

if data_start is None:
    raise RuntimeError("Could not find data start in EO GPS file.")

print(f"  Data starts at line {data_start}")

gps = pd.read_csv(
    GPS_FILE,
    skiprows=data_start,
    sep=r"\s+",
    header=None,
    names=EO_COLS,
    engine="python",
)

for col in ["EASTING", "NORTHING"]:
    gps[col] = pd.to_numeric(gps[col], errors="coerce")
gps = gps.dropna(subset=["EASTING", "NORTHING"]).reset_index(drop=True)
print(f"  {len(gps):,} EO records")

gps_e = gps["EASTING"].values.astype(float)
gps_n = gps["NORTHING"].values.astype(float)

# ─── 2. Read orthophoto (downsampled for display) ─────────────────────────────
print("Reading orthophoto …")
DOWNSAMPLE = 4  # read every 4th pixel to keep memory manageable

with rasterio.open(ORTHO_TIF) as src:
    tf = src.transform
    ortho_crs = src.crs
    width, height = src.width, src.height

    ortho_left   = tf.c
    ortho_top    = tf.f
    ortho_right  = tf.c + tf.a * width
    ortho_bottom = tf.f + tf.e * height  # tf.e < 0

    print(f"  Ortho extent  E:[{ortho_left:.1f}, {ortho_right:.1f}]  "
          f"N:[{ortho_bottom:.1f}, {ortho_top:.1f}]")
    print(f"  Pixel size: {tf.a:.4f} m  |  CRS: {ortho_crs}")

    out_w = width  // DOWNSAMPLE
    out_h = height // DOWNSAMPLE
    data = src.read(
        out_shape=(src.count, out_h, out_w),
        resampling=rasterio.enums.Resampling.average,
    )

if data.shape[0] >= 3:
    img = reshape_as_image(data[:3])
    img = np.clip(img, 0, 255).astype(np.uint8)
else:
    img = data[0]

# ─── 3. Check overlap ─────────────────────────────────────────────────────────
gps_e_min, gps_e_max = gps_e.min(), gps_e.max()
gps_n_min, gps_n_max = gps_n.min(), gps_n.max()

print(f"\n  GPS extent    E:[{gps_e_min:.1f}, {gps_e_max:.1f}]  "
      f"N:[{gps_n_min:.1f}, {gps_n_max:.1f}]")

e_overlap = gps_e_min < ortho_right  and gps_e_max > ortho_left
n_overlap = gps_n_min < ortho_top    and gps_n_max > ortho_bottom
overlaps  = e_overlap and n_overlap
if not overlaps:
    print("\n  WARNING: GPS extents do NOT overlap with the orthophoto.\n"
          "  Plotting both at their true coordinates for reference.")

print("\nPlotting …")
fig, ax = plt.subplots(figsize=(12, 10))

extent_img = [ortho_left, ortho_right, ortho_bottom, ortho_top]
if img.ndim == 3:
    ax.imshow(img, extent=extent_img, origin="upper", aspect="equal")
else:
    ax.imshow(img, extent=extent_img, origin="upper", aspect="equal", cmap="gray")

# Colour trajectory by frame index (proxy for time)
sc = ax.scatter(gps_e, gps_n, c=np.arange(len(gps_e)),
                cmap="plasma", s=2, linewidths=0, zorder=5)
plt.colorbar(sc, ax=ax, label="Frame index (time →)")

ax.set_xlabel("Easting (m)  UTM Zone 36")
ax.set_ylabel("Northing (m)")
ax.set_title("EO GPS Trajectory on Orthophoto\n"
             f"({len(gps_e):,} frames)")

if not overlaps:
    ax.annotate(
        "GPS and ortho do NOT overlap spatially",
        xy=(0.02, 0.97), xycoords="axes fraction",
        fontsize=9, color="red", va="top", ha="left",
        bbox=dict(boxstyle="round,pad=0.3", fc="white", alpha=0.8),
    )

# ─── 5. Save GPS positions to CSV ─────────────────────────────────────────────
csv_path = Path(r"C:\Users\Almog\Documents\code\test2024\scripts\utils_test"
                r"\trajectory_positions.csv")
gps.to_csv(csv_path, index=False)
print(f"GPS CSV saved → {csv_path}")

# ─── 6. Plot ──────────────────────────────────────────────────────────────────
plt.tight_layout()

out_path = Path(r"C:\Users\Almog\Documents\code\test2024\scripts\utils_test"
                r"\trajectory_on_ortho_2.png")
plt.savefig(out_path, dpi=150)
print(f"Saved → {out_path}")
plt.show()
