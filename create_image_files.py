#
# Module:       process_dataset.py
# Description:  
#
# Author:       Antonio, Emil, Gustav, Morten
# Version:      1.0
#

import os
import argparse
from tqdm import tqdm

# --- truckscenes-devkit imports ---
try:
    from truckscenes import TruckScenes
except ImportError:
    print("="*80)
    print("ERROR: truckscenes-devkit or its dependencies not found.")
    print("Please install it: pip install truckscenes-devkit pyquaternion numpy tqdm")
    print("(You might need to uninstall nuscenes-devkit first if conflicts arise)")
    print("="*80)
    exit(1)
# ---------------------------------

# --- Pillow (PIL) import for image conversion ---
try:
    from PIL import Image
except ImportError:
    print("="*80)
    print("ERROR: Pillow (PIL) library not found.")
    print("Please install it: pip install Pillow")
    print("="*80)
    exit(1)
# ---------------------------------


def copy_and_convert_images(dataroot: str, version: str, output_image_dir: str):
    """
    Finds all images in chronological order, converts them to PNG,
    and saves them sequentially in an 'image_2' folder.
    """
    
    print(f"Loading TruckScenes dataset version {version} from {dataroot}...")
    try:
        nusc = TruckScenes(version=version, dataroot=dataroot, verbose=True)
        if not all(hasattr(nusc, table) for table in ['sample', 'scene', 'calibrated_sensor', 'sensor']):
            raise RuntimeError("TruckScenes object missing essential tables.")
    except Exception as e:
        print(f"FATAL: Failed to initialize TruckScenes object: {e}")
        return

    # Define which sensors to use as the reference
    # These MUST match the other scripts
    LIDAR_SENSOR = 'LIDAR_RIGHT'
    CAM_SENSOR = 'CAMERA_RIGHT_FRONT' 

    # --- Start of chronological sorting logic ---
    if not isinstance(nusc.scene, list) or not nusc.scene:
         print(f"FATAL: nusc.scene table not loaded or empty.")
         return
    if not isinstance(nusc.sample, list) or not nusc.sample:
         print(f"FATAL: nusc.sample table not loaded or empty.")
         return

    print("Sorting scenes chronologically by first sample timestamp...")

    # 1. Create a timestamp lookup map for all samples
    sample_ts_map = {}
    try:
        for s in nusc.sample:
            if s.get('token') and s.get('timestamp'):
                sample_ts_map[s['token']] = s['timestamp']
    except Exception as e:
        print(f"FATAL: Error building sample timestamp map: {e}")
        return
    
    # 2. Helper function to get a scene's start timestamp
    def get_scene_timestamp(scene):
        first_token = scene.get('first_sample_token')
        if not first_token: return float('inf')
        return sample_ts_map.get(first_token, float('inf'))

    # 3. Sort all scenes directly by their first sample's timestamp
    try:
        sorted_scenes = sorted(nusc.scene, key=get_scene_timestamp)
    except Exception as e:
        print(f"FATAL: Error sorting scenes by timestamp: {e}. Aborting.")
        return
    
    print(f"Found {len(sorted_scenes)} scenes. Processing and copying images...")
    # --- End of chronological sorting logic ---

    # 4. Create output directory
    image_output_image_dir = os.path.join(output_image_dir, "image_2")
    os.makedirs(image_output_image_dir, exist_ok=True)
    
    file_index = 0
    copied_count = 0
    skipped_count = 0

    # 5. Loop through all scenes and samples in sorted order
    for scene in tqdm(sorted_scenes, desc="Processing Scenes"):
        current_sample_token = scene.get('first_sample_token')
        
        while current_sample_token:
            try:
                sample = nusc.get('sample', current_sample_token)
                if not isinstance(sample, dict):
                    raise ValueError("Sample not a dict")
                
                # Check if sample is valid (has data for both sensors)
                # This ensures we only copy images for which we have labels/calib
                is_valid_sample = False
                if 'data' in sample and isinstance(sample['data'], dict) and \
                   LIDAR_SENSOR in sample['data'] and CAM_SENSOR in sample['data']:
                    
                    lidar_token = sample['data'][LIDAR_SENSOR]
                    cam_token = sample['data'][CAM_SENSOR]
                    if isinstance(lidar_token, str) and isinstance(cam_token, str):
                        is_valid_sample = True
                
                if is_valid_sample:
                    # Get the camera data record
                    cam_data = nusc.get('sample_data', cam_token)
                    src_image_relative = cam_data.get('filename')
                    
                    if src_image_relative and (src_image_relative.endswith('.jpg') or src_image_relative.endswith('.jpeg')):
                        src_image_full = os.path.join(dataroot, src_image_relative)
                        dst_image_path = os.path.join(image_output_image_dir, f"{file_index:06d}.png")
                        
                        if os.path.exists(src_image_full):
                            try:
                                # Open JPG and save as PNG
                                with Image.open(src_image_full) as img:
                                    img.save(dst_image_path, "PNG")
                                copied_count += 1
                            except Exception as e:
                                print(f"Warning: Failed to convert {src_image_full}. Error: {e}")
                                skipped_count += 1
                        else:
                            print(f"Warning: Source image file not found: {src_image_full}")
                            skipped_count += 1
                        
                        # Increment file index *only* for valid, processed samples
                        file_index += 1
                    else:
                        print(f"Warning: No valid .jpg filename for cam_token {cam_token}")
                        skipped_count += 1
                else:
                    # This sample was skipped by the label/calib script, so we skip it here too
                    pass 

                # Advance to next sample
                current_sample_token = sample.get('next')
                if not isinstance(current_sample_token, str) or not current_sample_token:
                    current_sample_token = None
            
            except Exception as e:
                print(f"Error processing sample {current_sample_token}: {e}")
                current_sample_token = None # Stop processing this scene
                skipped_count += 1

    print("\nImage copying and conversion complete.")
    print(f"Total images converted: {copied_count}")
    print(f"Total samples skipped: {skipped_count}")
    print(f"Images saved to {image_output_image_dir}.")

def create_image_files(dataroot: str, version: str, output_image_dir: str):
    """
    Entry point for process_dataset.py
    Converts TruckScenes/nuScenes-format images into KITTI-style image_2 folder.
    """
    copy_and_convert_images(
        dataroot=dataroot,
        version=version,
        output_image_dir=output_image_dir
    )

def main():
    parser = argparse.ArgumentParser(description="Create image files in KITTI format from TruckScenes dataset.")
    parser.add_argument("--dataroot", type=str, required=True)
    parser.add_argument("--version", type=str, required=True)
    parser.add_argument("--output-dir", type=str, required=True)
    args = parser.parse_args()

    copy_and_convert_images(
        dataroot=args.dataroot,
        version=args.version,
        output_image_dir=args.output_image_dir
    )

if __name__ == "__main__":
    main()
