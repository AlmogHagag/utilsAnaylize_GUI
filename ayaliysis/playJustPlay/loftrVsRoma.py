# import cv2
# import numpy as np
# import matplotlib
# matplotlib.use('TkAgg')
# import matplotlib.pyplot as plt


import cv2
import numpy as np
import os
import matplotlib.pyplot as plt

print('run: C:\\Users\\850503\\Documents\\Almog\\navigation\\navIAI\\scripts\\matchesLoftr\\match2Images.py before')
print('run: C:\\Users\\850503\\Documents\\Almog\\navigation\\navIAI\\scripts\\matchesLoftr\\match2Images.py before')
print('run: C:\\Users\\850503\\Documents\\Almog\\navigation\\navIAI\\scripts\\matchesLoftr\\match2Images.py before')


def load_images_and_npz(folder_path, coors="LOFTR.npz"):
    # Get image files (assumes only two images are in the folder)
    image_files = [f for f in os.listdir(folder_path) if f.lower().endswith(('.png', '.jpg', '.jpeg')) and f[0:5]!='corre'  ]
    
    if len(image_files) != 2:
        print(folder_path)
        raise ValueError("Folder must contain exactly two image files.")

    # Sort images to ensure left and right order
    image_files.sort()
    img1_path = os.path.join(folder_path, image_files[0])
    img2_path = os.path.join(folder_path, image_files[1])
    
    # Load images
    img1 = cv2.imread(img1_path, cv2.IMREAD_COLOR)
    img2 = cv2.imread(img2_path, cv2.IMREAD_COLOR)

    if img1 is None or img2 is None:
        raise ValueError("Error loading images. Check the image files.")
    
    # Load NPZ file
    npz_path = os.path.join(folder_path, coors)
    data = np.load(npz_path)
    keys = data.files
    # Extract correspondence points
    pt1 = data[keys[1]]  # Shape: (N, 2)
    pt2 = data[keys[2]]  # Shape: (N, 2)

    return img1, img2, pt1, pt2

def plotCorrespondencesByLines(img1, img2, pt1, pt2, save_path=None):
    """
    Plots two images side by side and draws lines connecting matching points.
    
    Args:
        img1 (numpy.ndarray): First image.
        img2 (numpy.ndarray): Second image.
        pt1 (numpy.ndarray): Nx2 array of points in the first image.
        pt2 (numpy.ndarray): Nx2 array of corresponding points in the second image.
        save_path (str, optional): If provided, saves the output image.
    """
    # Convert images to color if they are grayscale
    if len(img1.shape) == 2:
        img1 = cv2.cvtColor(img1, cv2.COLOR_GRAY2BGR)
    if len(img2.shape) == 2:
        img2 = cv2.cvtColor(img2, cv2.COLOR_GRAY2BGR)
    
    # Get image dimensions
    h1, w1 = img1.shape[:2]
    h2, w2 = img2.shape[:2]
    
    # Create a blank canvas to concatenate images
    canvas = np.zeros((max(h1, h2), w1 + w2, 3), dtype=np.uint8)
    canvas[:h1, :w1] = img1
    canvas[:h2, w1:w1 + w2] = img2
    
    # Draw lines connecting corresponding points
    for (x1, y1), (x2, y2) in zip(pt1, pt2):
        x2 += w1  # Shift x-coordinates of points in img2
        color = tuple(np.random.randint(0, 255, size=3).tolist())  # Random color
        cv2.line(canvas, (int(x1), int(y1)), (int(x2), int(y2)), color, 16)
        cv2.circle(canvas, (int(x1), int(y1)), 3, color, -1)
        cv2.circle(canvas, (int(x2), int(y2)), 3, color, -1)
    
    # Display the result
    plt.figure(figsize=(12, 6))
    plt.imshow(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
    plt.axis('off')
    plt.show()
    
    # Save if a path is provided
    if save_path:
        cv2.imwrite(save_path, canvas)

def plot_correspondences(img1, img2, pt1, pt2, save_path):
    """
    Plots feature correspondences between two images on a 2-row subplot.
    
    Parameters:
        img1: First image (numpy array)
        img2: Second image (numpy array)
        pt1: (N, 2) array of points in img1
        pt2: (N, 2) array of points in img2
    """
    
    
    # Create figure and subplots
    # save_path = os.path.join(save_folder, "correspondences.png")
    fig, ax = plt.subplots(1, 2, figsize=(12, 6))

    # Convert images to RGB (if grayscale)
    if len(img1.shape) == 2:
        img1 = np.stack([img1] * 3, axis=-1)
    if len(img2.shape) == 2:
        img2 = np.stack([img2] * 3, axis=-1)

    # Display images
    ax[0].imshow(cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY), cmap="gray")
    ax[1].imshow(img2)
    if pt1.ndim==1:
        pt1 = np.expand_dims(pt1, axis=0)
        
    if pt2.ndim==1:
        pt2 = np.expand_dims(pt2, axis=0)
        
    num_points = (pt1.shape[0])
    # Generate distinct colors for each correspondence

    if num_points>500:
        num_points = 500
    colors = plt.cm.rainbow(np.linspace(0, 1, num_points))  # Use rainbow colormap for distinct colors

    # Plot points with matching colors
    for i in range(num_points):
        ax[0].scatter(pt1[i, 0], pt1[i, 1], color=colors[i], s=20, edgecolors='black')
        ax[1].scatter(pt2[i, 0], pt2[i, 1], color=colors[i], s=20, edgecolors='black')

    # Formatting
    ax[0].set_title("Image 1 (Left)")
    ax[1].set_title("Image 2 (Right)")
    for a in ax:
        a.axis("off")

    plt.tight_layout()
    if save_path :
        plt.savefig(save_path, dpi=300)  # Save figure
    # plt.show()

def compute_fundamental_matrix(pt1, pt2):
    # Compute fundamental matrix using RANSAC
    F, mask = cv2.findFundamentalMat(pt1, pt2, method=cv2.FM_RANSAC, ransacReprojThreshold=5.0, confidence=0.999999999999999)

    if F is None:
        raise ValueError("Fundamental matrix computation failed.")

    # print("Fundamental Matrix (F):")
    # print(F)
    
    return F, mask

def sampson_distance(F, pts1, pts2):
    """
    Computes the Sampson distance for a set of corresponding points given a fundamental matrix.
    
    Parameters:
    - F: (3x3) Fundamental matrix
    - pts1: (N,2) array of points in the first image (x, y)
    - pts2: (N,2) array of corresponding points in the second image (x', y')

    Returns:
    - distances: (N,) array of Sampson distances for each correspondence
    """
    # Convert to homogeneous coordinates (add a column of ones)
    pts1_h = np.hstack([pts1, np.ones((pts1.shape[0], 1))])  # (N, 3)
    pts2_h = np.hstack([pts2, np.ones((pts2.shape[0], 1))])  # (N, 3)

    # Compute epipolar constraint errors: x'.T * F * x
    Fx1 = np.dot(F, pts1_h.T).T  # (N,3)
    Ftx2 = np.dot(F.T, pts2_h.T).T  # (N,3)
    error = np.sum(pts2_h * Fx1, axis=1)  # (N,)

    # Compute squared norm of the gradient (denominator)
    denom = Fx1[:, 0]**2 + Fx1[:, 1]**2 + Ftx2[:, 0]**2 + Ftx2[:, 1]**2

    # Compute Sampson distance
    distances = (error**2) / denom

    return distances


def find_good_matches(img1, img2, pt1Loftr, pt2Loftr, pt1RoMa, pt2RoMa, threshold=5):
    """
    Finds good matches between two sets of correspondence points (LoFTR and RoMa).

    Parameters:
    - pt1Loftr: (N,2) array of keypoints in image 1 from LoFTR
    - pt2Loftr: (N,2) array of keypoints in image 2 from LoFTR
    - pt1RoMa: (M,2) array of keypoints in image 1 from RoMa
    - pt2RoMa: (M,2) array of keypoints in image 2 from RoMa
    - threshold: Maximum allowable distance for a match to be considered "good"

    Returns:
    - listMatch: List of good matches [[i, j, d], ...]
    """
    listMatch = []
    countBad = 0
    for i in range(len(pt1Loftr)):
        p1_loftr = pt1Loftr[i]
        p2_loftr = pt2Loftr[i]

        # Compute distances between LoFTR match and all RoMa matches
        distances1 = np.linalg.norm(pt1RoMa - p1_loftr, axis=1)
        j = np.argmin(distances1)
        distances2 = np.linalg.norm(pt2RoMa[j] - p2_loftr)

        # Compute min distance per match
        min_value = distances1[j]+ distances2

        
        if min_value < 2*threshold:
            # Compute final distance as sum of norms
            final_distance = distances1[j] + distances2
            listMatch.append([i, j, final_distance])
        else:
            # plot_correspondences(img1, img2, p1_loftr, p2_loftr, [])
            # plot_correspondences(img1, img2, pt1RoMa[j], pt2RoMa[j], [])
            # print(p1_loftr)
            # print(distances1[j])
            # print(distances2)
            if distances1[j]<5 and distances2>30:
                countBad +=1
    
    
    return listMatch, len(listMatch)/pt1Loftr.shape[0]*100 > 0.5


def main(folder_path):
    # Load images and feature correspondences
    img1, img2, pt1Loftr, pt2Loftr = load_images_and_npz(folder_path, 'LOFTR.npz')
    
    # F, mask = compute_fundamental_matrix(pt1Loftr, pt2Loftr)
    # pt1Loftr = pt1Loftr[mask.squeeze(),:]
    # pt2Loftr = pt2Loftr[mask.squeeze(),:]
    # plot_correspondences(img1, img2, pt1Loftr, pt2Loftr, os.path.join(folder_path, "correspLoftr.png"))
    
    img1, img2, pt1RoMa, pt2RoMa = load_images_and_npz(folder_path, 'RoMaPt.npz')
    F, mask = compute_fundamental_matrix(pt1RoMa, pt2RoMa)
    # pt1RoMa = pt1RoMa[mask.squeeze(),:]
    # pt2RoMa = pt2RoMa[mask.squeeze(),:]
    dis = sampson_distance(F, pt1RoMa, pt2RoMa)
    # plot_correspondences(img1, img2, pt1RoMa, pt2RoMa, os.path.join(folder_path, "correspRoMa.png"))
    ind = np.random.randint(0,pt1RoMa.shape[0],50)
    plotCorrespondencesByLines(img1, img2, pt1RoMa[ind,:], pt2RoMa[ind,:], os.path.join(folder_path, "correspRoMaLines.png"))
    
    dis = sampson_distance(F, pt1Loftr, pt2Loftr)
    
    return np.median(dis), np.percentile(dis, 90)
    # np.percentile(dis, 90)
    # Plot correspondences
    # plot_correspondences(img1, img2, pt1Loftr, pt2Loftr, os.path.join(folder_path, "correspLoftr.png"))

    
    matchGood = find_good_matches(img1, img2, pt1Loftr, pt2Loftr, pt1RoMa, pt2RoMa, threshold=np.sum(np.array(img2.shape[0:2])**2)**0.5*0.02)
    # Compute the fundamental matrix
    F, mask = compute_fundamental_matrix(pt1Loftr, pt2Loftr)
if __name__ == "__main__":
    
    print('run: C:\\Users\\850503\\Documents\\Almog\\navigation\\navIAI\\scripts\\matchesLoftr\\match2Images.py before')

    folder_path = 'C:\\Users\\850503\\Documents\\Almog\\data\\nav\\save\\matchSingleParis\\googleMaps\\'
    folder_path = 'C:\\Users\\850503\\Documents\\Almog\\data\\nav\\save\\matchSingleParis\\failPairsMatrix\\debug-modiin_2025-02-26_1303\\'
    # folder_path = 'C:\\Users\\850503\\Documents\\Almog\\data\\nav\\save\\matchSingleParis\\failPairsMatrix\\AleiZahavNightLight_2025\\'

    # folder_path = 'C:\\Users\\850503\\Documents\\Almog\\data\\nav\\save\\matchSingleParis\\googleMapsHard\\'
    
    folderList = [folder_  for folder_ in os.listdir(folder_path) if os.path.isdir(folder_path  + folder_) and 'saveMatches'!= folder_ ]
    if not folderList:
        folderList = folder_path
    main(folder_path + '\\1')
    # main(folder_path + '\\1')
    # main(folder_path + '\\206')
    meList = []
    for folder_path_ in folderList:
        median = main(folder_path + '\\' + folder_path_)
        meList.append([int(folder_path_), median[0], median[1]])
        print(folder_path_)
        
    
    medianArr = np.array(meList)
    
    fig, ax = plt.subplots(1, 1, figsize=(12, 6))
    ax.plot(medianArr[:,1], 'ro', label="50%")
    ax.plot(medianArr[:,2], 'bo', label="90%")
    ax.set_ylim(-1,20)
    ax.set_title('Sampson Distance median 50%, 90%')
    ax.set_xlabel('Scene/Images')
    ax.set_ylabel('median 50%, 90%')
    