from os import listdir
from os.path import isfile, join
import cv2





framePath = 'C:/Users/850503/Documents/Almog/navigation/magicBox/test set-MB1/Navigation and pixel/Nav and Pixel test set 11.10.2017 1.2/cam0/data/'  # frames
framePathWrite = 'C:/Users/850503/Documents/Almog/navigation/magicBox/test set-MB1/Navigation and pixel/Nav and Pixel test set 11.10.2017 1.2/cam0/dataPNG/'  # frames

videoFrames = [f for f in listdir(framePath) if isfile(join(framePath, f))]

for nameFile in videoFrames:
    I = cv2.imread(framePath + nameFile)
    cv2.imwrite(framePathWrite + nameFile[:-3] + 'png', I)
    
    