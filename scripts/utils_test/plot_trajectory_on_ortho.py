"""
Plot GPS trajectory on orthophoto.

GPS data:  Applanix POS export (UTM Zone 36 / WGS84)
Ortho:     GeoTIFF with TFW world file
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import rasterio
from rasterio.plot import reshape_as_image
from pathlib import Path

# ─── Paths ────────────────────────────────────────────────────────────────────
GPS_FILE = (
    r"C:\Users\Almog\OneDrive - Israel Aerospace Industries\Documents\Almog"
    r"\data\ofek_11_1\export_Mission 1WGS84_UTM36_elipsoid.txt"
)
ORTHO_TIF = (
    r"C:\Users\Almog\OneDrive - Israel Aerospace Industries\Documents\Almog"
    r"\data\session_2026-01-04_08-39-03_320\trajectories\trajec0001\ortho"
    r"\ortho_trajec0001.tif"
)

# ─── 1. Read GPS file ──────────────────────────────────────────────────────────
print("Reading GPS file …")

# The file has a comma-separated header line followed by 3 lines of
# units/blanks, then whitespace-delimited data rows.
with open(GPS_FILE, "r") as fh:
    all_lines = fh.readlines()

header_line = None
for idx, raw in enumerate(all_lines):
    if raw.strip().upper().startswith("TIME"):
        header_line = idx
        break

if header_line is None:
    raise RuntimeError("Could not find column header in GPS file.")

# Parse column names from the comma-separated header
col_names = [c.strip() for c in all_lines[header_line].split(",")]
# Make duplicate names unique
seen: dict = {}
unique_cols = []
for c in col_names:
    if c in seen:
        seen[c] += 1
        unique_cols.append(f"{c}_{seen[c]}")
    else:
        seen[c] = 0
        unique_cols.append(c)

# Data starts 4 lines after the header (blank + units line + blank)
data_start = header_line + 4

gps = pd.read_csv(
    GPS_FILE,
    skiprows=data_start,
    sep=r"\s+",
    header=None,
    names=unique_cols,
    engine="python",
)

# Coerce coordinate columns to numeric, drop bad rows
for col_name in ["EASTING", "NORTHING"]:
    gps[col_name] = pd.to_numeric(gps[col_name], errors="coerce")
gps = gps.dropna(subset=["EASTING", "NORTHING"]).reset_index(drop=True)
print(f"  {len(gps):,} GPS records")

gps_e = gps["EASTING"].values.astype(float)
gps_n = gps["NORTHING"].values.astype(float)

# ─── 2. Read orthophoto (downsampled for display) ─────────────────────────────
print("Reading orthophoto …")
DOWNSAMPLE = 4          # read every 4th pixel to keep memory manageable

with rasterio.open(ORTHO_TIF) as src:
    tf = src.transform          # affine transform from the TIF/TFW
    ortho_crs = src.crs
    width, height = src.width, src.height

    # Orthophoto bounding box in map coords
    ortho_left   = tf.c                    # upper-left easting
    ortho_top    = tf.f                    # upper-left northing
    ortho_right  = tf.c + tf.a * width     # lower-right easting
    ortho_bottom = tf.f + tf.e * height    # lower-right northing (tf.e < 0)

    print(f"  Ortho extent  E:[{ortho_left:.1f}, {ortho_right:.1f}]  "
          f"N:[{ortho_bottom:.1f}, {ortho_top:.1f}]")
    print(f"  Pixel size: {tf.a:.4f} m  |  CRS: {ortho_crs}")

    # Down-sampled read
    out_w = width  // DOWNSAMPLE
    out_h = height // DOWNSAMPLE
    data = src.read(
        out_shape=(src.count, out_h, out_w),
        resampling=rasterio.enums.Resampling.average,
    )

# Build display image (RGB or grayscale)
if data.shape[0] >= 3:
    img = reshape_as_image(data[:3])          # (H, W, 3)
    img = np.clip(img, 0, 255).astype(np.uint8)
else:
    img = data[0]                              # (H, W) grayscale

# Effective pixel size after downsampling
px = tf.a * DOWNSAMPLE
py = tf.e * DOWNSAMPLE   # negative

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

# ─── 4. Convert GPS → pixel coords on the downsampled image ──────────────────
#   col = (E - ortho_left) / px
#   row = (N - ortho_top ) / py    (py < 0, so northing → row increases downward)
col = (gps_e - ortho_left) / px
row = (gps_n - ortho_top)  / py

# ─── 5. Plot ──────────────────────────────────────────────────────────────────
print("\nPlotting …")
fig, ax = plt.subplots(figsize=(12, 10))

# Show ortho
extent_img = [ortho_left, ortho_right, ortho_bottom, ortho_top]
if img.ndim == 3:
    ax.imshow(img, extent=extent_img, origin="upper", aspect="equal")
else:
    ax.imshow(img, extent=extent_img, origin="upper", aspect="equal", cmap="gray")

# Colour trajectory by time index
sc = ax.scatter(gps_e, gps_n, c=np.arange(len(gps_e)),
                cmap="plasma", s=1, linewidths=0, zorder=5)
plt.colorbar(sc, ax=ax, label="Frame index (time →)")

ax.set_xlabel("Easting (m)  UTM Zone 36")
ax.set_ylabel("Northing (m)")
ax.set_title("GPS Trajectory on Orthophoto\n"
             f"({len(gps_e):,} points)")

if not overlaps:
    ax.annotate(
        "GPS and ortho do NOT overlap spatially",
        xy=(0.02, 0.97), xycoords="axes fraction",
        fontsize=9, color="red",
        va="top", ha="left",
        bbox=dict(boxstyle="round,pad=0.3", fc="white", alpha=0.8),
    )

plt.tight_layout()

out_path = Path(r"C:\Users\Almog\Documents\code\test2024\scripts\utils_test"
                r"\trajectory_on_ortho.png")
plt.savefig(out_path, dpi=150)
print(f"Saved → {out_path}")
plt.show()
