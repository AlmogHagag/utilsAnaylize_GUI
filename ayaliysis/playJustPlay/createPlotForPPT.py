import cv2
import numpy as np
import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt



x = np.linspace(0, 70, int(70/5))

f = 7000/x + 8*np.random.randn(x.shape[0])

fig, ax = plt.subplots(1,1, num=100)
ax.plot(x,f)
ax.set_xlabel('Degree')
ax.set_ylabel('Number of Pt')
ax.set_title('match Number as function of Degree')
plt.show()
