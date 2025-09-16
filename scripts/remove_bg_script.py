import os
import openslide
import numpy as np
import cv2
from PIL import Image

input_dir = "Histology Data/TCGA_PAAD/slides/Unsorted"
output_dir = "Histology Data/TCGA_PAAD/slides/Unsorted/output"
os.makedirs(output_dir, exist_ok=True)

def remove_background(svs_path, output_path, level=0):
    slide = openslide.OpenSlide(svs_path)
    img = slide.read_region((0, 0), level, slide.level_dimensions[level]).convert("RGB")
    img_np = np.array(img)

    # Convert to HSV and create tissue mask
    hsv = cv2.cvtColor(img_np, cv2.COLOR_RGB2HSV)
    lower = np.array([0, 10, 20])
    upper = np.array([179, 255, 255])
    mask = cv2.inRange(hsv, lower, upper)

    # Morphological operations to clean mask
    kernel = np.ones((5,5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    # Apply mask to image
    img_np[mask == 0] = [255, 255, 255]  # Set background to white

    # Save as PNG
    Image.fromarray(img_np).save(output_path)

for fname in os.listdir(input_dir):
    if fname.endswith(".svs"):
        svs_path = os.path.join(input_dir, fname)
        output_path = os.path.join(output_dir, fname.replace(".svs", "_nobg.png"))
        print(f"Processing {fname} ...")
        remove_background(svs_path, output_path)

print("Done. Output saved in:", output_dir)