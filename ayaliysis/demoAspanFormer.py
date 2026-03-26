import os
import sys
ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
# sys.path.insert(0, ROOT_DIR)
sys.path.insert(0, 'c:\\Users\\850503\\Documents\\Almog\\navigation\\deepMatchers\\ml-aspanformer')
sys.path.insert(0, 'c:\\Users\\850503\\Documents\\Almog\\navigation\\deepMatchers\\ml-aspanformer\\\demo')

from src.ASpanFormer.aspanformer import ASpanFormer 
from src.config.default import get_cfg_defaults
from src.utils.misc import lower_config
import demo_utils 

import cv2
import torch
import numpy as np
import argparse
import random
from matplotlib import pyplot as plt
import pickle


def drawlines(img1, img2, lines, pts1, pts2, figNum):
    ''' img1 - image on which we draw the epilines for the points in img2
    lines - corresponding epilines '''
    r,c = img1.shape[0:2]
    img2 = img2.squeeze()
    for r,pt1,pt2 in zip(lines,pts1,pts2):
        r = r[0]
        colorLines = tuple(np.random.randint(0,255,3).tolist())
        x0,y0 = map(int, [0, -r[2]/r[1] ])
        x1,y1 = map(int, [c, -(r[2]+r[0]*c)/r[1] ])
        img1 = cv2.line(img1, (x0,y0), (x1,y1), colorLines,2)
        img1_1 = cv2.circle(img1,tuple([int(pt1[0]), int(pt1[1])]), 5, colorLines, -1)
        img2_2 = cv2.circle(img2,tuple([int(pt2[0]), int(pt2[1])]), 5, colorLines, -1)
    

    return img1_1,img2_2
    
def filterFandmntal(im1RGB, im2RGB, pt1, pt2, DebugFlag = 1):
    
            # self.CorrespondenceDebug(im1RGB, im1RGB, pt2, pt1) # past point, source image and rotated
            
            N = int(np.round(pt1.shape[0]*90/100))  # Need to rotate before 
            inputNumbers =range(0,pt1.shape[0])

            randIn1 = np.array(random.sample(inputNumbers, N), np.int32)
            randIn2 = np.array(random.sample(inputNumbers, N), np.int32)

            F0, mask = cv2.findFundamentalMat(pt1, pt2, cv2.FM_RANSAC, ransacReprojThreshold=25) # RANSAC
            F1, mask1 = cv2.findFundamentalMat(pt1[randIn1,:], pt2[randIn1,:], cv2.FM_8POINT) # take all points
            F2, mask2 = cv2.findFundamentalMat(pt1[randIn2,:], pt2[randIn2,:], cv2.FM_8POINT)
                            
            LofterNavPt = np.concatenate((pt1, np.ones((pt1.shape[0],1))), axis=1)
            LofterOrthoPt = np.concatenate((pt2, np.ones((pt2.shape[0],1))), axis=1)
            
            
            if DebugFlag:
                lines1 = cv2.computeCorrespondEpilines(LofterOrthoPt,2,F1)
                img5,img6 = drawlines(im1RGB,im2RGB.copy(),lines1,LofterNavPt,LofterOrthoPt, 31)
                lines1 = cv2.computeCorrespondEpilines(LofterOrthoPt,2,F2)
                img5,img6 = drawlines(im1RGB,im2RGB.copy(),lines1,LofterNavPt,LofterOrthoPt, 32)
                lines1 = cv2.computeCorrespondEpilines(LofterOrthoPt,2,F0)
                img5,img6 = drawlines(im1RGB,im2RGB.copy(),lines1,LofterNavPt,LofterOrthoPt, 30)
            
            disLofter0 = [cv2.sampsonDistance(LofterNavPt[j,:],LofterOrthoPt[j,:],np.float64(F0))<20 for j in range(LofterOrthoPt.shape[0])]
            disLofter1 = [cv2.sampsonDistance(LofterNavPt[j,:],LofterOrthoPt[j,:],np.float64(F1))<25 for j in range(LofterOrthoPt.shape[0])]
            disLofter2 = [cv2.sampsonDistance(LofterNavPt[j,:],LofterOrthoPt[j,:],np.float64(F2))<25 for j in range(LofterOrthoPt.shape[0])]
            
            goodInd = np.logical_or(disLofter1,disLofter2)
            goodInd = np.logical_or(disLofter0,goodInd)
            vPtsNavH = LofterNavPt[goodInd,0:2]
            PtsOrthoH = LofterOrthoPt[goodInd,0:2]
            
            return  vPtsNavH, PtsOrthoH 




root = 'C:/Users/850503/Documents/Almog/navigation/deepMatchers/ml-aspanformer/demo/display/'
parser = argparse.ArgumentParser()

parser.add_argument('--config_path', type=str, default='C:/Users/850503/Documents/Almog/navigation/deepMatchers/ml-aspanformer/configs/aspan/outdoor/aspan_test.py',
  help='path for config file.')


# parser.add_argument('--img0_path', type=str, default='D:/loftrData/googleMaps/21/1.jpg', help='path for image0.')
# parser.add_argument('--img1_path', type=str, default='D:/loftrData/googleMaps/21/googleMap.jpg', help='path for image1.')  

# parser.add_argument('--img0_path', type=str, default='C:/Users/850503/Documents/Almog/data/nav/save/simulator/WP_10_880/im880.png', help='path for image0.')
# parser.add_argument('--img1_path', type=str, default='C:/Users/850503/Documents/Almog/data/nav/save/simulator/WP_10_880/4.png', help='path for image1.')  

# parser.add_argument('--img0_path', type=str, default='C:/Users/850503/Documents/Almog/data/nav/save/haza/3/1.png', help='path for image0.')
# parser.add_argument('--img1_path', type=str, default='C:/Users/850503/Documents/Almog/data/nav/save/haza/3/2.png', help='path for image1.')  

parser.add_argument('--img0_path', type=str, default='C:/Users/850503/Desktop/1/1.png', help='path for image0.')
parser.add_argument('--img1_path', type=str, default='C:/Users/850503/Desktop/1/2.png', help='path for image1.')  

parser.add_argument('--weights_path', type=str, default='C:/Users/850503/Documents/Almog/navigation/deepMatchers/ml-aspanformer/weights/outdoor.ckpt',
  help='path for model weights.')
parser.add_argument('--long_dim0', type=int, default=1024,
  help='resize for longest dim of image0.')
parser.add_argument('--long_dim1', type=int, default=1024,
  help='resize for longest dim of image1.')

args = parser.parse_args()


if __name__=='__main__':
  
    config = get_cfg_defaults()
    config.merge_from_file(args.config_path)
    _config = lower_config(config)
    
    
    root = 'C:/Users/850503/Documents/Almog/navigation/navIAI/cvUtils/'
    with open(root + 'config.pkl', 'wb') as file:
        pickle.dump(_config, file)
    with open(root + 'config.pkl', 'rb') as file:
        _configLoad = pickle.load(file)
    
    matcher = ASpanFormer(config=_config['aspan'])
    state_dict = torch.load(args.weights_path, map_location='cpu')['state_dict']
    matcher.load_state_dict(state_dict, strict=False)
    matcher.cuda(),matcher.eval()

    img0, img1 = cv2.imread(args.img0_path), cv2.imread(args.img1_path)
    img0_g, img1_g = cv2.imread(args.img0_path,0), cv2.imread(args.img1_path,0)
    
    img0, img1 = demo_utils.resize(img0, args.long_dim0), demo_utils.resize(img1, args.long_dim1)
    img0_g, img1_g = demo_utils.resize(img0_g, args.long_dim0), demo_utils.resize(img1_g, args.long_dim1)
    
    data={'image0':torch.from_numpy(img0_g/255.)[None,None].cuda().float(),
          'image1':torch.from_numpy(img1_g/255.)[None,None].cuda().float()} 
    
    with torch.no_grad():   
      matcher(data,online_resize=True)
      corr0, corr1=data['mkpts0_f'].cpu().numpy(), data['mkpts1_f'].cpu().numpy()

    F_hat, mask_F = cv2.findFundamentalMat(corr0,corr1,method=cv2.FM_RANSAC,ransacReprojThreshold=10)
    pt1FF, pt2FF  = filterFandmntal(img0, img1, corr0,corr1,0)
    
    ind = np.random.randint(0,pt1FF.shape[0],20)
    display = demo_utils.draw_match(img0, img1, pt1FF[ind,:], pt2FF[ind,:])
    cv2.imwrite(root + '/FFmatchs.png',display)
    
    if mask_F is not None:
      mask_F = mask_F[:,0].astype(bool) 
    else:
      mask_F = np.zeros_like(corr0[:,0]).astype(bool)



    display = demo_utils.draw_match(img0, img1, np.zeros((0,0)), np.zeros((0,0)))
    cv2.imwrite(root + '/images.png',display)

    displayAll = demo_utils.draw_match(img0, img1, corr0[mask_F], corr1[mask_F])
    cv2.imwrite(root + '/match.png',displayAll)    

    ind = np.random.randint(0,np.sum(mask_F), 15)
    corr00 =  corr0[mask_F][ind, :]
    corr11 =  corr1[mask_F][ind, :]
    display_ransac = demo_utils.draw_match(img0, img1, corr00, corr11)
    cv2.imwrite(root + '/match_ransac2.png',display_ransac)
    print('\n')
    print('save result in ', root)
    print('\n')
    ind = np.random.randint(0,np.sum(mask_F), 15)
    # for i in range(ind.shape[0]):
    corr00 =  corr0[mask_F][ind, :]
    corr11 =  corr1[mask_F][ind, :]
    display_ransac = demo_utils.draw_match(img0, img1, corr00, corr11)
    cv2.imwrite(root + '/match_ransac.png',display_ransac)
    print(len(corr1),len(corr1[mask_F]))
    

