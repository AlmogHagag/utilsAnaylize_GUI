import subprocess
import json
import pickle
import os
import numpy as np
import shutil
import cv2
from datetime import datetime, timedelta
from findOrtho import find_tfw_for_location
import math


def geodetic_to_ned(lon1, lat1, h1, lon2, lat2, h2):
    """
    Convert geodetic coordinates to NED vector
    pt1 (lon1, lat1, h1) is the reference origin
    pt2 (lon2, lat2, h2) is the target point
    """
    
    # Earth parameters (WGS84)
    a = 6378137.0  # Semi-major axis (meters)
    f = 1/298.257223563  # Flattening
    e2 = 2*f - f*f  # Eccentricity squared
    
    # Convert to radians
    lat1_rad = math.radians(lat1)
    lon1_rad = math.radians(lon1)
    lat2_rad = math.radians(lat2)
    lon2_rad = math.radians(lon2)
    
    # Difference in coordinates
    dlat = lat2_rad - lat1_rad
    dlon = lon2_rad - lon1_rad
    dh = h2 - h1
    
    # Radius of curvature in meridian
    M = a * (1 - e2) / (1 - e2 * math.sin(lat1_rad)**2)**(3/2)
    # Radius of curvature in prime vertical
    N = a / (1 - e2 * math.sin(lat1_rad)**2)**0.5
    
    # NED coordinates
    north = dlat * (M + h1)
    east = dlon * (N + h1) * math.cos(lat1_rad)
    down = -dh  # Negative because down is positive in NED
    
    return north, east, down


def calculate_bearing(lat1, lon1, lat2, lon2):
    """
    Calculates the initial bearing (azimuth) from point2 to point1 in degrees.
    Assumes a spherical Earth.

    Args:
        lat1, lon1: Latitude and longitude of point1 (destination) in degrees.
        lat2, lon2: Latitude and longitude of point2 (start) in degrees.

    Returns:
        The bearing in degrees, clockwise from North (0-360).
    """

    # Convert degrees to radians
    lat1_rad = math.radians(lat1)
    lon1_rad = math.radians(lon1)
    lat2_rad = math.radians(lat2)
    lon2_rad = math.radians(lon2)

    delta_lon = lon1_rad - lon2_rad

    Y = math.sin(delta_lon) * math.cos(lat1_rad)
    X = math.cos(lat2_rad) * math.sin(lat1_rad) - \
        math.sin(lat2_rad) * math.cos(lat1_rad) * math.cos(delta_lon)

    bearing_rad = math.atan2(Y, X)

    # Convert bearing to degrees
    bearing_deg = math.degrees(bearing_rad)

    # Normalize to 0-360 degrees
    bearing_deg = (bearing_deg + 360) % 360

    return bearing_deg


def rotationPlaneToCamera(data):

            # 3D rotation on X axis (roll) by rollAngle (SensorRoll)
        rollAngle = float(data['Roll Angle'])
        roll_rad = np.deg2rad(rollAngle)
        # 3D rotation matrix around X axis
        R_roll = np.array([
            [1, 0, 0],
            [0, np.cos(roll_rad), -np.sin(roll_rad)],
            [0, np.sin(roll_rad),  np.cos(roll_rad)]
        ])
        
        # 3D rotation on Y axis (pitch) by pitchAngle (SensorElevation)
        pitchAngle = float(data['Pitch Angle'])
        pitch_rad = np.deg2rad(pitchAngle)
        # 3D rotation matrix around Y axis
        R_pitch = np.array([
            [np.cos(pitch_rad), 0, np.sin(pitch_rad)],
            [0, 1, 0],
            [-np.sin(pitch_rad), 0, np.cos(pitch_rad)]
        ])
        
        # 3D rotation on Z axis (yaw) by yawAngle (angleFromNorth)
        yawAngle = float(data['GPS Track'])
        yaw_rad = np.deg2rad(yawAngle)
        # 3D rotation matrix around Z axis
        R_yaw = np.array([
            [np.cos(yaw_rad), -np.sin(yaw_rad), 0],
            [np.sin(yaw_rad),  np.cos(yaw_rad), 0],
            [0, 0, 1]
        ])
        
        Rplane = R_yaw @  R_pitch @ R_roll # This Rplane muli by 1,0,0  body -> NED
        # Rplane = R_roll @  R_pitch @ R_yaw  # This Rplane muli by 1,0,0

        # Create rotation matrix for Sensor Relative Elevation Angle (pitch, Y axis)
        sensor_elevation_angle = float(data['Sensor Relative Elevation Angle'])
        sensor_elevation_rad = np.deg2rad(sensor_elevation_angle)
        R_sensor_elevation = np.array([
            [np.cos(sensor_elevation_rad), 0, np.sin(sensor_elevation_rad)],
            [0, 1, 0],
            [-np.sin(sensor_elevation_rad), 0, np.cos(sensor_elevation_rad)]
        ])
        
        # 3D rotation on Z axis (azimuth) by Sensor Relative Azimuth Angle
        azimuth_angle = float(data['Sensor Relative Azimuth Angle'])
        azimuth_rad = np.deg2rad(azimuth_angle)
        R_sensor_azimuth = np.array([
            [np.cos(azimuth_rad), -np.sin(azimuth_rad), 0],
            [np.sin(azimuth_rad),  np.cos(azimuth_rad), 0],
            [0, 0, 1]
        ])
        
        Rcam =  R_sensor_elevation @ R_sensor_azimuth    #body -> NED  R_sensor_azimuth @ R_sensor_elevation

        return Rplane, Rcam, R_sensor_elevation, R_sensor_azimuth



def format_timestamp(ms_to_add, timestamp_str):
    # Original timestamp string
    # timestamp_str = '2024:08:08 11:50:05.365000Z'

    # Parse the timestamp (removing the 'Z' at the end)
    dt = datetime.strptime(timestamp_str[:-1], '%Y:%m:%d %H:%M:%S.%f')


    # Add milliseconds as timedelta
    new_dt = dt + timedelta(milliseconds=ms_to_add)

    # Format new datetime
    new_timestamp_str = new_dt.strftime('%Y:%m:%d %H:%M:%S.%f')[:-3] + 'Z'
    
    return new_timestamp_str


def read_metadata_with_exiftool(exiftool_path, file_path, output_txt):
    # Run exiftool and get output in JSON format


    with open(output_txt, 'w') as outfile:
        resultMeta = subprocess.run(
            [exiftool_path, '-ee', '-c', '%.10f deg', file_path],
            stdout=outfile,
            stderr=subprocess.PIPE,
            text=True,
            check=True
        )
    return resultMeta

def parse_exiftool_txt(file_path):
    blocks = []
    current_block = {}
    current_lines = []

    with open(file_path, 'r', encoding='utf-8') as f:
        lines = f.readlines()

    for line in lines:
        line = line.strip()
        if not line:
            continue  # skip empty lines

        if ':' in line:
            key, value = line.split(':', 1)
            key = key.strip()
            value = value.strip()

            # Detect new GPS Date Time (start of new block)
            if key == 'GPS Date Time':
                if current_block:
                    blocks.append(current_block)
                    current_block = {}
                current_block[key] = value
            else:
                current_block[key] = value

    # Add the last block
    if current_block:
        blocks.append(current_block)

    return blocks

def save_blocks_as_json(blocks, output_file):
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(blocks, f, indent=4)

def save_blocks_as_pickle(blocks, output_file):
    with open(output_file, 'wb') as f:
        pickle.dump(blocks, f)


def read_ts_file_index(file_path, frameInd):

    cap = cv2.VideoCapture(file_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))  # Total number of frames

    fps = cap.get(cv2.CAP_PROP_FPS)  # Frames per second
    cap.set(cv2.CAP_PROP_POS_FRAMES, frameInd)  # Jump to frame 100
    
    ret, frame = cap.read()
    timestamp_ms = cap.get(cv2.CAP_PROP_POS_MSEC)
    cap.release()
    
    return frame, timestamp_ms, total_frames


def read_ts_file(file_path):

    cap = cv2.VideoCapture(file_path)

    fps = cap.get(cv2.CAP_PROP_FPS)  # Frames per second
    frame_index = 0

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        # Get timestamp of current frame (in milliseconds)
        timestamp_ms = cap.get(cv2.CAP_PROP_POS_MSEC)

        print(f"Frame {frame_index} at {timestamp_ms:.3f} ms")

        frame_index += 1

    cap.release()
    return frame_index
# Example usage


def main(orthoPath, root, rootSorce, exiftool_path):
    
    # orthoPath = 'C:/Users/850503/OneDrive - Israel Aerospace Industries/Documents/Almog/data/nav/maps/'
    # exiftool_path = r"C:/Users/850503/OneDrive - Israel Aerospace Industries/Documents/Almog/navigation/softwares/exiftool-13.29_64/exiftool.exe"

    # rootSorce = 'C:/Users/850503/OneDrive - Israel Aerospace Industries/Documents/Almog/data/nav/Videos to MBT/sourceVideos/'
    # root = 'C:/Users/850503/OneDrive - Israel Aerospace Industries/Documents/Almog/data/nav/Videos to MBT/'
    nameVideos = [file  for file in  os.listdir(rootSorce) if file.endswith('.ts')]
    
    findVideo = 'ARIG_DEMO_260225_00015_20250226090645'
    findVideo = 'ARIG_DEMO_260225_00022_20250226093115'
    indexVideo = [i for i, nameVideo in enumerate(nameVideos) if findVideo in nameVideo  ]
        
    # nameVideo = "telnof_070924_00039_filtered.ts"
    from pyproj import Proj
    myProj = Proj(proj='utm', zone=36, ellps='WGS84')
    
    '''
    1. The loop get ts videos and extract metadata to json file using exiftool tool, if json file does not exist.
    2. After having json file syncornize the frames to metadata, using json.
    3. Create metadata to each frame we choose the metadata contain geo location angles and hopefully path to ortho photo to register the frame. 
    '''
    for nameVideo_ in nameVideos[5:6]: 
        try:
            print(nameVideo_)
            src_file = os.path.join(root, nameVideo_)
            dst_dir = os.path.join(root, nameVideo_[0:-3])
            dst_file = os.path.join(dst_dir, nameVideo_)
                
            if not os.path.exists(root + nameVideo_[0:-3]):
                #----------------------------------------------------------------------
                # 1. The loop get ts videos and extract metadata to json file using exiftool tool, if json file does not exist.
                os.makedirs(root + nameVideo_[0:-3], exist_ok=True)
                shutil.copy2(src_file, dst_file) # Copy the video file to the new directory
                        
                file_path = dst_dir +  '/' + nameVideo_
                output_txt = dst_dir + nameVideo_[0:-3] + "_metaData.txt"
                metadata = read_metadata_with_exiftool(exiftool_path, file_path, output_txt)
                blocks = parse_exiftool_txt(output_txt)
                save_blocks_as_json(blocks, dst_dir +  '/'+ nameVideo_[0:-3] + 'json.json') # Save as JSON
            
            #----------------------------------------------------------------------
            # 2. After having json file syncornize the frames to metadata, using json.
            json_path = dst_dir + '/' + nameVideo_[0:-3] + 'json.json'
            if os.path.exists(json_path):
                with open(json_path, 'r', encoding='utf-8') as f:
                    blocks = json.load(f)
            else:
                blocks = []
            
            firstFrameTimestamp_ms = blocks[1]['GPS Date Time']
            
            frame, timestamp_ms, total_frames  = read_ts_file_index(dst_file, 0)

            #----------------------------------------------------------------------
            # 3. Create metadata to each frame we choose the metadata contain geo location angles and hopefully path to ortho photo to register the frame. 
            for index in range(2600, total_frames, 2):  # len(blocks), int(len(blocks)/100)
                print(index)
                # index= 1000
                frame, timestamp_ms, _  = read_ts_file_index(dst_file, index)
                frameTimestamp = format_timestamp(timestamp_ms, firstFrameTimestamp_ms)
                t0 = datetime.strptime(frameTimestamp[:-1], '%Y:%m:%d %H:%M:%S.%f')

                deltaList = []
                for i,blocks_ in enumerate(blocks):
                    if 'GPS Date Time' in blocks_:
                        blocks_['GPS Date Time']
                        t = datetime.strptime(blocks_['GPS Date Time'][:-1], '%Y:%m:%d %H:%M:%S.%f')
                        delta = t0 - t
                        deltaList.append(abs(delta))
                        
                closest_index = min(range(len(deltaList)), key=lambda i: abs(deltaList[i]))
                metaFrame = blocks[closest_index]
                
                centerFrameGeo = [float(metaFrame['Frame Center Longitude'].split()[0]), float(metaFrame['Frame Center Latitude'].split()[0])]
                # example centerFrameGeo [35.0001830026, 31.9134727269]
                
                UTMcoordinate = np.array([myProj(centerFrameGeo[0], centerFrameGeo[1])], np.float32).squeeze(0) 
                # pathOrtho = find_tfw_for_location(orthoPath, UTMcoordinate)
                pathOrtho = ''
                metaFrame['orthoPath'] = pathOrtho
                
                save_blocks_as_json(metaFrame, dst_dir + '/' + str(index).zfill(6) + '.json')
                cv2.imwrite(dst_dir + '/' + str(index).zfill(6) + '.jpg', frame)

                
        except Exception as e:
            print(f"Error processing {nameVideo_}: {e}")
            continue    
            
            
        # Save as Pickle
        # save_blocks_as_pickle(blocks, 'exif_blocks.pkl')
if __name__=='__main__':
    
    orthoPath = 'C:/Users/850503/OneDrive - Israel Aerospace Industries/Documents/Almog/data/nav/maps/'
    exiftool_path = r"C:/Users/850503/OneDrive - Israel Aerospace Industries/Documents/Almog/navigation/softwares/exiftool-13.29_64/exiftool.exe"

    rootSorce = 'C:/Users/850503/OneDrive - Israel Aerospace Industries/Documents/Almog/data/nav/Videos to MBT/sourceVideos/'
    root = 'C:/Users/850503/OneDrive - Israel Aerospace Industries/Documents/Almog/data/nav/Videos to MBT/'
    
    main(orthoPath, root, rootSorce, exiftool_path)