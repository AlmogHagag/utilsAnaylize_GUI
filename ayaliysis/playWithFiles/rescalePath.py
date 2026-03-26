import os
from PIL import Image

def resize_images_in_folder(root_folder, output_folder, scale_factor=3):
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)

    for dirpath, _, filenames in os.walk(root_folder):
        for filename in filenames:
            if filename.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.gif', '.tiff')):
                input_path = os.path.join(dirpath, filename)
                rel_path = os.path.relpath(dirpath, root_folder)
                output_dir = os.path.join(output_folder, rel_path)
                if not os.path.exists(output_dir):
                    os.makedirs(output_dir)
                output_path = os.path.join(output_dir, filename)

                with Image.open(input_path) as img:
                    new_size = (img.width // scale_factor, img.height // scale_factor)
                    resized_img = img.resize(new_size, Image.LANCZOS)
                    resized_img.save(output_path)
                print(f"Resized and saved: {output_path}")

if __name__ == "__main__":
    root_folder = "C:\\Users\\850503\\OneDrive - Israel Aerospace Industries\\Documents\\Almog\\data\\nav\\slam\\thermal_2025-02-20-10-31-52-126322375_479_analyzed\\thermal_test_6_356\\allFrames\\output\\"
    output_folder = "C:\\Users\\850503\\OneDrive - Israel Aerospace Industries\\Documents\\Almog\\data\\nav\\slam\\thermal_2025-02-20-10-31-52-126322375_479_analyzed\\thermal_test_6_356\\allFrames\\output2\\"
    resize_images_in_folder(root_folder, output_folder)