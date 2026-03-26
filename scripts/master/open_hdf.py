import h5py
import numpy as np
import matplotlib.pyplot as plt

import numpy as np
import matplotlib.pyplot as plt
from osgeo import gdal, osr


root = 'C:\\Users\\850503\\OneDrive - Israel Aerospace Industries\\Documents\\Almog\\data\\master\\MASTERL1B_2262800_12_20220905_2304_2321_V02\\'

# try:
#     with h5py.File(root + 'MASTERL1B_2262800_12_20220905_2304_2321_V02.hdf', 'r') as f:
#         # List the datasets in the file
#         print(f.keys())

#         # Example: Read a dataset (replace 'dataset_name' with the actual dataset)
#         #data = f['dataset_name'][:]
#         #Example of how to display a band if the file contained image data.
#         #plt.imshow(data)
#         #plt.show()

# except FileNotFoundError:
#     print("File not found.")
# except Exception as e:
#     print(f"An error occurred: {e}")
    
    
#     import h5py
import os

def generate_image_from_hdf(hdf_file_path, output_image_path):
    """Generates an image from a MAIAC HDF file."""
    # hdf_file_path = 'C:/Users/850503/OneDrive - Israel Aerospace Industries/Documents/Almog/data/master/MASTERL1B_2262800_12_20220905_2304_2321_V02/MASTERL1B_2262800_12_20220905_2304_2321_V02.hdf'
    print(os.listdir(hdf_file_path))
    try:
        with h5py.File(hdf_file_path + '1.hdf', 'r') as f:
            # Assuming you want to visualize a specific band (e.g., band 12)
            band_data = f['/ImageData/BandData12'][:] #Adapt the path as required.
            latitude = f['/Geolocation/Latitude'][:]
            longitude = f['/Geolocation/Longitude'][:]

            # Basic visualization (replace with more advanced processing if needed)
            plt.imshow(band_data)
            plt.colorbar()  # Add a colorbar for reference
            plt.title("MAIAC Band 12")
            plt.savefig("tmp_image.png") #save to a temp file.
            plt.close()

            #Georeferencing.
            rows, cols = band_data.shape
            xmin, ymax, xres, yres = [longitude.min(), latitude.max(), (longitude.max() - longitude.min()) / cols, (latitude.min() - latitude.max()) / rows]

            driver = gdal.GetDriverByName('GTiff')
            dataset = driver.Create(output_image_path, cols, rows, 1, gdal.GDT_Float32) #adapt to the correct datatype.
            dataset.SetGeoTransform((xmin, xres, 0, ymax, 0, yres))

            srs = osr.SpatialReference()
            srs.ImportFromEPSG(4326) #WGS 84
            dataset.SetProjection(srs.ExportToWkt())

            dataset.GetRasterBand(1).WriteArray(band_data)
            dataset.FlushCache()
            dataset = None #close the dataset

            print(f"Image saved to: {output_image_path}")

    except FileNotFoundError:
        print("File not found.")
    except KeyError as e:
        print(f"Key error: {e}. Check the dataset paths in the HDF file.")
    except Exception as e:
        print(f"An error occurred: {e}")

# Example usage:
hdf_file = root 
output_tiff = 'output_image.tif'


# root + 'MASTERL1B_2262800_12_20220905_2304_2321_V02.hdf'
generate_image_from_hdf(hdf_file, output_tiff)


