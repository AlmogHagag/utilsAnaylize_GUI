import subprocess
import re
import os

root = 'C:/Users/850503/OneDrive - Israel Aerospace Industries/Documents/Almog/data/nav/Videos to MBT/ARIG_DEMO_260225_00015_20250226090645.ts'
command = ['ffmpeg -i ' + root + ' -map 0:1 -c copy -f data telemetry.klv']
# result = subprocess.run(command, capture_output=True, text=True)

import klvdata

with open("./ayaliysis/playJustPlay/telemetry.klv", "rb") as f:
    data = f.read()

packets = klvdata.StreamParser(data)
for packet in packets:
    print(packet)
    
# 31.52' 39.59'' N 34.58' 42.18'' E 
# Latitude: 31 + (52/60) + (39.59/3600) = approximately 31.877663888
# Longitude: 34 + (58/60) + (42.18/3600) = approximately 34.978383333





command = ['ffmpeg -i ./16_sec.ts -map 0:1 -c copy -f data telemetry.klv']
result = subprocess.run(command, capture_output=True, text=True)

# Extract PIDs using ffprobe (example)
command = ['ffprobe', '-i', './16_sec.ts', '-show_packets', '-show_entries', 'packet=pid', '-of', 'compact=p=0:nk=1']
result = subprocess.run(command, capture_output=True, text=True)

# Parse the output
pids = re.findall(r'pid\|(\d+)', result.stdout)

if '4609' in pids:
    print("Video/audio PID found: 4609")
if '601' in pids:
    print("Telemetry PID found: 601")

# you will need to add code to get the data, and parse it.