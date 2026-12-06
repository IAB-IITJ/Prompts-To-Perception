import os
import cv2
import argparse
import numpy as np
import pandas as pd

from tqdm import tqdm
from collections import Counter
from PIL import Image, ImageFile, ImageEnhance, ImageFilter
ImageFile.LOAD_TRUNCATED_IMAGES = True

def degrade_image_set(image_path, output_path):
    # Load image using PIL
    img = Image.open(image_path)

    low_res = img.resize((img.width // 4, img.height // 4), Image.BILINEAR)
    low_res = low_res.resize((img.width, img.height), Image.BILINEAR)

    blurred = low_res.filter(ImageFilter.GaussianBlur(2))

    enhancer = ImageEnhance.Brightness(blurred)
    darkened = enhancer.enhance(0.6)  

    darkened_cv = cv2.cvtColor(np.array(darkened), cv2.COLOR_RGB2BGR)
    noise = np.random.normal(0, 25, darkened_cv.shape).astype(np.uint8)
    noisy_image = cv2.addWeighted(darkened_cv, 0.9, noise, 0.3, 0)

    # Convert back to PIL and save
    final_image = Image.fromarray(cv2.cvtColor(noisy_image, cv2.COLOR_BGR2RGB))
    final_image.save(output_path)

parser = argparse.ArgumentParser()
parser.add_argument("--src", default="extra")
parser.add_argument("--dst", default="extra/degraded")
parser.add_argument("--pths", nargs="+", required=True)   ### pths = ['flux_g2.5_i30/', 'sd3.5_turbo_g2.5_i30/', 'sdxl_g9.0_i50/', 'SORA/']
args = parser.parse_args()

for pth in args.pths:
    srcpth = os.path.join(args.src, pth)
    dstpth = os.path.join(args.dst, pth)
    os.makedirs(dstpth, exist_ok=True)

    images = os.listdir(srcpth)
    for img_pth in tqdm(images, desc=pth):
        spth = os.path.join(srcpth, img_pth)
        dpth = os.path.join(dstpth, img_pth)
        degrade_image_set(spth, dpth)
