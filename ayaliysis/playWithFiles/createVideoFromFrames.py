import cv2
import os

def create_video_from_frames(frames_path, output_path, frame_rate):
    # Get all frame file names sorted
    frame_files = sorted([int(f[0:-4]) for f in os.listdir(frames_path) if f.endswith(('.png', '.jpg', '.jpeg'))])

    # Read the first frame to get the width and height
    first_frame_path = os.path.join(frames_path, str(frame_files[0]) + '.png'  )
    first_frame = cv2.imread(first_frame_path)
    height, width, layers = first_frame.shape

    # Define the codec and create VideoWriter object
    fourcc = cv2.VideoWriter_fourcc(*'mp4v') # Codec
    out = cv2.VideoWriter(output_path, fourcc, frame_rate, (width, height))

    for frame_file in frame_files:
        frame_path = os.path.join(frames_path, str(frame_file) + '.png')
        frame = cv2.imread(frame_path)
        
        if frame is None:
            print(f"Error reading frame {frame_path}")
            continue
        
        out.write(frame)  # Write the frame to the video

    # Release the VideoWriter object
    out.release()
    print(f"Video saved at {output_path}")

# Example usage
frames_path = []
frames_path.append('C:/Users/850503/Desktop/19_6/step4/2_4/150/')  # Replace with your path to frames
frames_path.append('C:/Users/850503/Desktop/19_6/step4/2_4/300/')  # Replace with your path to frames
# frames_path.append('C:/Users/850503/Desktop/19_6/step4/2_4/600/')  # Replace with your path to frames

frames_path.append('C:/Users/850503/Desktop/19_6/step4/9_4/150/')  # Replace with your path to frames
frames_path.append('C:/Users/850503/Desktop/19_6/step4/9_4/300/')  # Replace with your path to frames
frames_path.append('C:/Users/850503/Desktop/19_6/step4/9_4/600/')  # Replace with your path to frames

frames_path.append('C:/Users/850503/Desktop/19_6/step4/25_4/150/')  # Replace with your path to frames
frames_path.append('C:/Users/850503/Desktop/19_6/step4/25_4/300/')  # Replace with your path to frames
frames_path.append('C:/Users/850503/Desktop/19_6/step4/25_4/600/')  # Replace with your path to frames

for frames_path_ in frames_path:
    lenStr = frames_path_[-4:-1]
    k = [i for i in range(len(frames_path_)) if frames_path_.startswith('_', i)]
    stVideo = frames_path_[frames_path_.find('step4')+6:k[-1]]
    output_path = 'C:/Users/850503/Desktop/19_6/video_' +stVideo + '_'+ lenStr +  '_4.mp4'  
    frame_rate = 30  # Frames per second
    create_video_from_frames(frames_path_, output_path, frame_rate)



# import cv2
# import matplotlib.pyplot as plt
# import os


# # choose codec according to format needed
# fourcc = cv2.VideoWriter_fourcc(*'mp4v') 
# video = cv2.VideoWriter('video.avi', fourcc, 1, (width, height))

# for j in range(0,5):
#     img = cv2.imread(str(j) + '.png')
#     video.write(img)

# cv2.destroyAllWindows()
# video.release()