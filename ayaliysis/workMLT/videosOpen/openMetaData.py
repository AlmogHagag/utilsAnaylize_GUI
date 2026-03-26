import os
from pymediainfo import MediaInfo

root= 'C:/Users/850503/OneDrive - Israel Aerospace Industries/Documents/Almog/data/nav/Videos to MBT/'
videoList = os.listdir(root)

for vidName in videoList:
    media_info = MediaInfo.parse(root + vidName)
    print('-------------------------------------------------')
    print('root + vidName   ', root + vidName)
    for track in media_info.tracks:
        if track.track_type == "General":
            print(f"GPS Latitude: {track.tagged_date}")
            print(f"GPS Longitude: {getattr(track, 'gps_longitude', 'Not Available')}")
            print(f"GPS Altitude: {getattr(track, 'gps_altitude', 'Not Available')}")
        

media_info = MediaInfo.parse(root + videoList[0])
for track in media_info.tracks:
    print(track)
    print(type(track))
    
    
import subprocess
import json

for vidName in videoList:
    print('-------------------------------------------------')
    print('root + vidName   ', root + vidName)
    video_file = root + vidName
    
    # Run ffprobe to get metadata
    cmd = [
        "ffprobe", "-v", "quiet", "-print_format", "json",
        "-show_format", "-show_streams", video_file
    ]

    result = subprocess.run(cmd, capture_output=True, text=True)
    metadata = json.loads(result.stdout)

    # Extract GPS data if available
    tags = metadata.get("format", {}).get("tags", {})
    gps_latitude = tags.get("gps_latitude", "Not Available")
    gps_longitude = tags.get("gps_longitude", "Not Available")

    print(f"GPS Latitude: {gps_latitude}")
    print(f"GPS Longitude: {gps_longitude}")
    
    
    output_json = root + vidName[0:-3] +"_metadata.json"

    # Convert output to JSON
    metadata = json.loads(result.stdout)

    # Save to a JSON file
    with open(output_json, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=4)
