import csv
import os
import random
import string
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

CLUE_LABELS = ("SIZE", "VICTIM", "CRIME", "TIME", "PLACE", "MOTIVE", "WEAPON", "BANDIT")
CLUE_CHARACTERS = string.ascii_uppercase + string.digits


def quick_clear(path, file_type):
    '''
    '''
    if path.exists() and path.is_dir():
        deleted_count = 0
        
        # path.glob find all files matching the pattern (e.g., *.jpg)
        for file in path.glob(f"*{file_type}"):
            if file.is_file():  # Safety check to ensure it's a file, not a folder
                file.unlink()   # Delete the file
                deleted_count += 1
                
        print(f"Cleared {deleted_count} '{file_type}' files from: {path}")
    else:
        path.mkdir() # If no path is found, make new one
        print(f"Directory not found. Created empty folder at: {path}")


def generate_random_clue(rng):
    # Match generate_random_text() in train/text_crnn/train_crnn.ipynb.
    words = [
        "".join(rng.choices(CLUE_CHARACTERS, k=rng.randint(2, 8)))
        for _ in range(rng.randint(1, 3))
    ]
    return " ".join(words)[:11].rstrip()


def loadCrimesProfileCompetition(script_folder_path):
    """Generate clue values and write the score tracker's answer key."""
    seed_setting = os.environ.get("ENPH353_CLUE_SEED")
    if seed_setting is None:
        seed = random.SystemRandom().getrandbits(64)
    else:
        try:
            seed = int(seed_setting)
        except ValueError:
            raise ValueError("ENPH353_CLUE_SEED must be an integer.") from None

    print(f"ENPH353_CLUE_SEED={seed}", flush=True)
    rng = random.Random(seed)
    clues = [(label, generate_random_clue(rng)) for label in CLUE_LABELS]

    with (script_folder_path / "clues.csv").open("w", newline="", encoding="utf-8") as plates_file:
        csv.writer(plates_file).writerows(clues)
    for label, value in clues:
        print(f"{label}:{value}")

    return clues


def banner_generator(script_dir, num_signs):
    '''
    @brief
    '''

    text = loadCrimesProfileCompetition(script_dir.parent)

    output_path = script_dir.parent / 'models' / 'clue_board' / 'banners'
    base_banner_path = script_dir.parent / "clueboard_scripts" / "clue_banner.png"
    
    quick_clear(output_path, ".jpg")

    banner_paths_array = []

    banner = cv2.imread(base_banner_path.as_posix())

    # Generate the images with text
    for i in range(num_signs):
        blank_plate_pil = Image.fromarray(banner)
        draw = ImageDraw.Draw(blank_plate_pil)
        font_size = 90
        monospace = ImageFont.truetype("/usr/share/fonts/truetype/ubuntu/UbuntuMono-R.ttf", font_size)

        font_color = (255,0,0)
        draw.text((250, 30), text[i][0], font_color, font=monospace)
        draw.text((30, 250), text[i][1], font_color, font=monospace)
        # Convert back to OpenCV image and save
        populated_banner = np.array(blank_plate_pil)
        
        jpg_name = f"banner_{i}.jpg"
        banner_paths_array.append("banners/" + jpg_name)
        cv2.imwrite(str(output_path / jpg_name), populated_banner)

def sdf_generator(script_dir, num_signs):
    '''
    '''
    output_path = script_dir.parent / 'models' / 'clue_board'

    quick_clear(output_path, ".sdf")

    clueboard_sdf_paths = []

    for i in range(num_signs):
        model_name = f"clueboard_{i}"

        sdf_template = f"""<?xml version="1.0"?>
<sdf version="1.8">
    <model name="{model_name}">
        <static>true</static>
        <link name="clueboard_link">
            <collision name='collision'>
                <pose>0 0 0.04 0 0 0</pose>
                <geometry>
                    <box>
                        <size>0.2 0.01 0.16</size>
                    </box>
                </geometry>
            </collision>

            <visual name='visual'>
                <geometry>
                    <box>
                        <size>0.2 0.01 0.16</size>
                    </box>
                </geometry>
                <material>
                    <ambient>0 0 1 1</ambient>
                    <diffuse>1 1 1 1</diffuse>
                    <specular>0 0.5 0 0</specular>
                    <emissive>0 0 0 1</emissive>
                </material>
            </visual>
        </link>
        <link name="banner_link">
            <pose>0 0.01 0.02 0 0 0</pose>
            <collision name="collision">
                <geometry>
                    <box>
                        <size>1e-6 1e-6 1e-6</size>
                    </box>
                </geometry>
            </collision>

            <visual name="visual">
                <geometry>
                    <box>
                        <size>0.15 1e-4 0.1</size>
                    </box>
                </geometry>
                
                <material>
                    <ambient>1 1 1 1</ambient>
                    <diffuse>1 1 1 1</diffuse>
                    <specular>0.1 0.1 0.1 1</specular>

                    <pbr>
                        <metal>
                            <albedo_map>banners/banner_{i}.jpg</albedo_map>
                        </metal>
                    </pbr>
                </material>
            </visual>
        </link>
    </model>
</sdf>
        """

        full_sdf_path = output_path / f"{model_name}.sdf"
        full_sdf_path.write_text(sdf_template)
        clueboard_sdf_paths.append(full_sdf_path.as_posix())
    
    return clueboard_sdf_paths
        

def main():
    script_dir = Path(__file__).resolve().parent
    num_signs = 8

    banner_generator(script_dir, num_signs)
    sdf_paths = sdf_generator(script_dir, num_signs)
    return sdf_paths

if __name__ == "__main__":
    main()