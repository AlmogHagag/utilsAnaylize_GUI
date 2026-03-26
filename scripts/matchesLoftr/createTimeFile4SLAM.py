import numpy as np
from os import listdir
from os.path import isfile, join
import os

root = 'C:\\Users\\850503\\Documents\\dockerTest\\docker_build\\almog\\dataPNG\\'
framePath = root + 'image_0\\'

frames = [f for f in os.listdir(framePath) if f.endswith(('.png', '.jpg', '.jpeg'))]
# Define the number of lines you want in the file
num_lines = frames.__len__()

# Define the name of the output file
output_file = root + 'times2.txt'

# Open the file for writing
with open(output_file, 'w') as file:
    time = 0
    # Write lines with running index
    for i in range(0, num_lines + 1):
        file.write(f'{time}\n')
        time = time + 0.1

print(f'{num_lines} lines written to {output_file}')
