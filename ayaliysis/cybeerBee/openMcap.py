from mcap.reader import make_reader
import os
import numpy as np
import cv2



root = ('C:\\Users\\850503\\OneDrive - Israel Aerospace Industries\\Documents\\Almog\\data\\nav\\slam\\'
    'thermal_2025-02-20-10-31-49-056322500-001\\thermal_2025-02-20-10-31-49-056322500\\')

root = ('C:\\Users\\850503\\Documents\\Almog\\data\\nav\\MLT\\cyberrbee\\thermal_2025-02-20-10-31-51-927740750_419\\')

run in the pc this code is not 🙅 


fileList = [ file for file in os.listdir(root) if file[-4:]=='mcap']
print(fileList[0])
# Open the .mcap file
for fileList_ in fileList:
    print(fileList_)
    with open(root + fileList_, "rb") as f:
        reader = make_reader(f)
        
        # Iterate over messages
        for msg in reader.iter_messages():
            # print(f"Topic: {msg.topic}, Timestamp: {msg.log_time}, Data: {msg.data}")


            # print(msg)
            # print('msg[2].sequence ', msg[2].sequence)
            if msg[2].sequence>0:
                
                data = msg[2].data  # Extracts raw binary data (bytes)
                image_data = np.frombuffer(msg[2].data, dtype=np.uint8)
                image = cv2.imdecode(image_data, cv2.IMREAD_COLOR)
                

                # Convert binary data to a NumPy array
                array = np.frombuffer(msg[2].data, dtype=np.uint8)  # Adjust dtype if needed

                # Reshape to (640, 512)
                array = array.reshape((640, 512))

                print(array.shape)  # Should output (640, 512)

                
                
            # cv2.imshow("Extracted Image", image)
            # cv2.waitKey(0)
            # cv2.destroyAllWindows()
    