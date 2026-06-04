#importing json handling
import json

#importing random
import random

#importing path handling
from pathlib import Path

#importing cv2
import cv2

#importing numpy
import numpy as np


#setting paths
SPLIT_PATH = Path("data/processed/agrivla/splits/croporweed2_session_split.json")
OUTPUT_DIR = Path("outputs/debug/split_sample_overlays")


#setting colors in bgr
COLOR_CROP = np.array([0, 180, 0], dtype=np.uint8)
COLOR_WEED = np.array([0, 0, 255], dtype=np.uint8)
COLOR_BACKGROUND = np.array([0, 0, 0], dtype=np.uint8)


#loading split json
def load_split(path: Path):
    #opening file
    with path.open("r", encoding="utf-8") as file:
        #loading json
        return json.load(file)


#creating colored mask
def colorize_mask(mask):
    #creating color image
    color = np.zeros((mask.shape[0], mask.shape[1], 3), dtype=np.uint8)

    #coloring crop
    color[mask == 0] = COLOR_CROP

    #coloring weed
    color[mask == 1] = COLOR_WEED

    #background/other remains black
    color[mask >= 2] = COLOR_BACKGROUND

    #returning color mask
    return color


#creating overlay
def make_overlay(image, mask):
    #colorizing mask
    color_mask = colorize_mask(mask)

    #creating vegetation mask
    vegetation = mask < 2

    #copying image
    overlay = image.copy()

    #blending only crop/weed pixels
    overlay[vegetation] = cv2.addWeighted(
        image[vegetation],
        0.55,
        color_mask[vegetation],
        0.45,
        0,
    )

    #returning overlay
    return overlay


#drawing legend
def draw_legend(image, image_id):
    #setting font
    font = cv2.FONT_HERSHEY_SIMPLEX

    #drawing background
    cv2.rectangle(image, (5, 5), (430, 78), (0, 0, 0), -1)

    #writing image id
    cv2.putText(image, image_id, (12, 25), font, 0.55, (255, 255, 255), 1, cv2.LINE_AA)

    #crop legend
    cv2.circle(image, (20, 48), 7, tuple(COLOR_CROP.tolist()), -1)
    cv2.putText(image, "Crop", (35, 53), font, 0.5, (255, 255, 255), 1, cv2.LINE_AA)

    #weed legend
    cv2.circle(image, (110, 48), 7, tuple(COLOR_WEED.tolist()), -1)
    cv2.putText(image, "Weed", (125, 53), font, 0.5, (255, 255, 255), 1, cv2.LINE_AA)


#main function
def visualize_samples():
    #creating output dir
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    #loading split
    split_data = load_split(SPLIT_PATH)

    #setting random seed
    random.seed(7)

    #looping splits
    for split_name in ["train", "val", "test"]:
        #reading items
        items = split_data["splits"][split_name]

        #sampling items
        sample_items = random.sample(items, min(10, len(items)))

        #creating split output folder
        split_output_dir = OUTPUT_DIR / split_name
        split_output_dir.mkdir(parents=True, exist_ok=True)

        #processing samples
        for item in sample_items:
            #reading paths
            image_path = Path(item["image_path"])
            mask_path = Path(item["mask_path"])

            #loading image
            image = cv2.imread(str(image_path))

            #loading mask
            mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)

            #skipping bad sample
            if image is None or mask is None:
                print(f"skipping unreadable sample: {item['image_id']}")
                continue

            #resizing mask if needed
            if mask.shape[:2] != image.shape[:2]:
                mask = cv2.resize(mask, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_NEAREST)

            #making overlay
            overlay = make_overlay(image, mask)

            #drawing legend
            draw_legend(overlay, item["image_id"])

            #saving overlay
            output_path = split_output_dir / f"{item['image_id']}.jpg"
            cv2.imwrite(str(output_path), overlay)

    #printing done
    print(f"saved sample overlays to: {OUTPUT_DIR}")


#if running directly
if __name__ == "__main__":
    #visualizing samples
    visualize_samples()