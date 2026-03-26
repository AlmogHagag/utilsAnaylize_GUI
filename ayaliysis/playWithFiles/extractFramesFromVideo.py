import cv2
import matplotlib.pyplot as plt
import os
import numpy as np

videopath = 'C:/Users/850503/Documents/Almog/data/track/Stockholm by Drone in 4K (30 min long!).mp4'  #We got kicked out for flying our FPV drones in the city _.mp4'
pathSave = 'C:\\Users\\850503\\Desktop\\19_6\\'

videopath = 'C:/Users/850503/Documents/Almog/data/nav/haifa.MP4'
pathSave = 'C:/Users/850503/Documents/Almog/data/nav/save/'

cap = cv2.VideoCapture(videopath)

for timeFrame in [[4,00] ]:  # [7,24] , [2,50],  [4,12], [6,3], [8,32], [9,2]    # [8,9] ,[7,47] 
    
    for stepSize in [5]:
        
        mintue = timeFrame[0]
        sec = timeFrame[1]
        milliseconds = mintue*60*1000 + 1000*sec
        saveRoot = pathSave + 'minute_' + str(mintue) +'_sec_'+ str(sec) + '_step_' + str(stepSize)

        if not os.path.exists(saveRoot):
            os.mkdir(saveRoot) 

        for videoLen in [30*4]:
            saveRootFolder = saveRoot + '/' + str(videoLen)
            if not os.path.exists(saveRootFolder):
                os.mkdir(saveRootFolder) 
            
            cap.set(cv2.CAP_PROP_POS_MSEC, milliseconds)
            for i in range(1,videoLen+1):
                

                    # milliseconds = sec*1000+60*minutes*1000 +msec
                    # cap.set(cv2.CAP_PROP_POS_MSEC, milliseconds)
                    for step in range(0, stepSize):
                        res, frame = cap.read()

                    # cv2.imwrite('C:\\Users\\850503\\Desktop\\19_6\\1\\' + str(minutes) + '_' + str(sec)+ '_' + str(msec) + '.png' ,frame)
                    cv2.imwrite(saveRootFolder  + '/' + str(i) + '.png' ,frame)
                    # i +=1
            
fig, ax = plt.subplots(1,1,num=1)
ax.imshow(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
plt.show()


