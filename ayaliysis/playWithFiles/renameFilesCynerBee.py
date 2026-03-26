import os


# rootSavePath = r'C:\Users\850503\OneDrive - Israel Aerospace Industries\Documents\Almog\data\nav\slam\thermal_2025-02-20-10-31-52-126322375_479_analyzed\thermal_test_6_356\allFrames\results\filter'
# count = 1
# startImageInd = 0
# for indFrame in range(startImageInd, 3822, setUpNav['anchorStep']):  #videoFrames.__len__() 3822
    
#     runTimeFrame = time.time()    
#     print('----------------------')
#     print('indFrame = ', indFrame, ' ,frame  =',  videoFrames[indFrame] )
#     imNav = cv2.imread(framePath + videoFrames[indFrame])
#     imNav = cv2.resize(imNav, (imNav.shape[1] // 2, imNav.shape[0] // 2))
#     # save_path = os.path.join(rootSavePath, f"{count:05d} _ " + videoFrames[indFrame][:-4]  +  ".png")
#     save_path = os.path.join(rootSavePath, f"{count:05d}.png")

#     cv2.imwrite(save_path, imNav)
#     count += 1
#     if count>1616:
#         break
    
    
# rootSavePath = r'C:\Users\850503\OneDrive - Israel Aerospace Industries\Documents\Almog\data\nav\slam\thermal_2025-02-20-10-31-52-126322375_479_analyzed\thermal_test_6_356\allFrames\results\notUsePastFilter'
# rootSavePath = r'C:\Users\850503\OneDrive - Israel Aerospace Industries\Documents\Almog\data\nav\slam\thermal_2025-02-20-10-31-52-126322375_479_analyzed\thermal_test_6_356\allFrames\results\filter'
# # List all files in the directory
# rootSavePath_ =  r'C:\Users\850503\OneDrive - Israel Aerospace Industries\Documents\Almog\data\nav\slam\thermal_2025-02-20-10-31-52-126322375_479_analyzed\thermal_test_6_356\allFrames\results\\imagePairsMatrix'
# files = [f  for f in os.listdir(rootSavePath) if os.path.isfile(os.path.join(rootSavePath, f))]
# # Sort files by name
# files.sort()

# # Rename files in sorted order
# for idx, filename in enumerate(files):
#     old_path = os.path.join(rootSavePath, filename)
#     new_filename = f"{idx:05d}.png"
#     new_filename = filename.split('_')[0][0:-1] + '.png' 
#     new_path = os.path.join(rootSavePath_, new_filename)
#     os.rename(old_path, new_path)



rootPath = "C:/Users/Almog/OneDrive - Israel Aerospace Industries/Documents/Almog/data/session_2026-01-04_15-10-34_128/frames/"
rootPath = "C:/Users/Almog/OneDrive - Israel Aerospace Industries/Documents/Almog/data/session_2026-01-04_08-39-03_320/trajectories/trajec0002/frames/"
rootPath = "C:/Users/Almog/OneDrive - Israel Aerospace Industries/Documents/Almog/data/session_2026-01-04_08-39-03_320/trajectories/trajec0001/frames/"

fileNames = os.listdir(rootPath)

for fileName in fileNames:
    fileName_ = fileName.split('_')[1] 
    os.rename(rootPath+fileName, rootPath + fileName_)




