"""
create_calib_files.py

Generates KITTI-style calibration files for the ManTruckScenes dataset.
This script is designed to be imported by process_dataset.py.

It creates one .txt file per sample, all containing the same
hard-coded identity matrix calibration, as this is a common
requirement for LiDAR-only models like PointPillars.
"""

import os
import argparse
from typing import List, Dict
import numpy as np
from tqdm import tqdm

try:
    from truckscenes import TruckScenes
except ImportError as e:
    print("="*80)
    print("ERROR (create_calib_files.py): truckscenes-devkit not found.")
    print("Please install it: pip install truckscenes-devkit pyquaternion numpy tqdm")
    print("(You might need to uninstall nuscenes-devkit first if conflicts arise)")
    print("="*80)
    raise e

# --- Helper Function ---

def generate_calibration_text() -> str:
    """
    Generates a hard-coded KITTI calibration string using identity matrices.
    This is often used as a placeholder for LiDAR-only models.
    """
    
    # Format for scientific notation
    sci_format = "{:.12e}"

    # Create standard 3x4 identity projection matrix
    P_identity = np.eye(3, 4, dtype=np.float64)
    P_str = ' '.join(map(lambda x: sci_format.format(x), P_identity.flatten()))
    
    # Create standard 3x3 identity rotation matrix
    R_identity = np.eye(3, dtype=np.float64)
    R_str = ' '.join(map(lambda x: sci_format.format(x), R_identity.flatten()))

    # Create standard 3x4 identity transform matrix
    Tr_identity = np.eye(3, 4, dtype=np.float64)
    Tr_str = ' '.join(map(lambda x: sci_format.format(x), Tr_identity.flatten()))

    # Assemble the final text block
    calib_lines = [
        f"P0: {P_str}",
        f"P1: {P_str}",
        f"P2: {P_str}",
        f"P3: {P_str}",
        f"R0_rect: {R_str}",
        f"Tr_velo_to_cam: {Tr_str}",
        f"Tr_imu_to_velo: {Tr_str}"
    ]
    
    return "\n".join(calib_lines)


def get_chronological_scenes(nusc: TruckScenes) -> List[Dict]:
    """
    Fetches all scenes and sorts them chronologically by their first sample's
    timestamp. This ensures the file indices (000000, 000001, etc.)
    are in the correct temporal order.
    """
    if not isinstance(nusc.scene, list) or not nusc.scene:
         print("FATAL: nusc.scene table not loaded or empty.")
         return []
         
    if not isinstance(nusc.sample, list) or not nusc.sample:
         print("FATAL: nusc.sample table not loaded or empty.")
         return []

    print("Sorting scenes chronologically by first sample timestamp...")

    # 1. Create a timestamp lookup map for all samples
    sample_ts_map = {}
    try:
        for s in nusc.sample:
            if s.get('token') and s.get('timestamp'):
                sample_ts_map[s['token']] = s['timestamp']
    except Exception as e:
        print(f"FATAL: Error building sample timestamp map: {e}")
        return []

    # 2. Helper function to get a scene's start timestamp
    def get_scene_timestamp(scene):
        first_token = scene.get('first_sample_token')
        if not first_token:
            return float('inf') # Put scenes with no samples last
        
        ts = sample_ts_map.get(first_token)
        if ts is None:
             print(f"Warning: Could not find timestamp for first_sample_token {first_token} (scene {scene.get('token')}).")
             return float('inf')
        return ts

    # 3. Sort all scenes directly by their first sample's timestamp
    try:
        sorted_scenes = sorted(nusc.scene, key=get_scene_timestamp)
    except Exception as e:
        print(f"FATAL: Error sorting scenes by timestamp: {e}. Aborting.")
        return []
    
    return sorted_scenes

# --- Main Function ---

def create_calib_files(dataroot: str, version: str, output_calib_dir: os.PathLike):
    """
    Generates one dummy calibration .txt file for every sample in the dataset,
    named sequentially (000000.txt, 000001.txt, etc.).
    """
    print(f"Loading TruckScenes dataset version {version} from {dataroot}...")
    try:
        nusc = TruckScenes(version=version, dataroot=dataroot, verbose=False)
        if not all(hasattr(nusc, table) for table in ['sample', 'scene']):
            raise RuntimeError("TruckScenes object missing 'sample' or 'scene' tables.")
    except Exception as e:
        print(f"FATAL: Failed to initialize TruckScenes object: {e}")
        return

    # 1. Get the single, hard-coded calibration text
    calibration_text = generate_calibration_text()

    # 2. Get all scenes in the correct chronological order
    sorted_scenes = get_chronological_scenes(nusc)
    if not sorted_scenes:
        print("No scenes found to process.")
        return

    print(f"Total scenes to process: {len(sorted_scenes)}")
    print(f"Generating dummy calibration files in: {output_calib_dir}")

    # 3. Loop through all scenes and samples to create a file for each one
    file_index = 0
    total_samples = 0
    skipped_samples = 0

    for scene in tqdm(sorted_scenes, desc="Processing Scenes (Calib)"):
        
        current_sample_token = scene.get('first_sample_token')
        if not current_sample_token:
            continue # Skip scenes with no samples

        # Loop through samples in this scene chronologically
        while current_sample_token:
            try:
                sample = nusc.get('sample', current_sample_token)
                if not isinstance(sample, dict):
                     raise ValueError(f"Fetched sample {current_sample_token} is not a dict.")
            except Exception as e:
                print(f"Error getting sample record {current_sample_token}: {e}. Stopping scene.")
                break 
            
            # --- This is the key part ---
            # We must find all *valid* samples that will have a corresponding
            # label, image, and velodyne file.
            # We use the same sensors as the other scripts for consistency.
            LIDAR_SENSOR = 'LIDAR_RIGHT'
            CAM_SENSOR = 'CAMERA_RIGHT_FRONT'
            
            if ('data' in sample and 
                isinstance(sample['data'], dict) and
                LIDAR_SENSOR in sample['data'] and 
                CAM_SENSOR in sample['data']):

                # This is a valid sample, write a calib file for it
                output_filename = os.path.join(output_calib_dir, f"{file_index:06d}.txt")
                try:
                    with open(output_filename, 'w') as f:
                         f.write(calibration_text)
                    file_index += 1 # Increment index ONLY on successful write
                    total_samples += 1
                except IOError as e:
                    print(f"Error writing file {output_filename}: {e}")
                    skipped_samples += 1
            else:
                # This sample is missing required sensor data, it will be
                # skipped by the other scripts, so we skip it here too.
                skipped_samples += 1

            # Advance to the next sample in the scene
            current_sample_token = sample.get('next')
            if not isinstance(current_sample_token, str) or not current_sample_token:
                current_sample_token = None # End of scene

    print("\nCalibration file generation complete.")
    print(f"Created {total_samples} calibration files.")
    print(f"Skipped {skipped_samples} samples (missing sensor data).")


# --- Standalone execution ---
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate KITTI-format dummy calibration files.")
    parser.add_argument(
        "--dataroot",
        type=str,
        required=True,
        help="Path to the root of your man-truckscenes dataset."
    )
    parser.add_argument(
        "--version",
        type=str,
        required=True,
        help="The dataset version to load (e.g., 'v1.0-mini')."
    )
    parser.add_argument(
        "--output_calib_dir",
        type=str,
        required=True,
        help="Directory to save the converted KITTI-format 'calib' files."
    )
    args = parser.parse_args()

    os.makedirs(args.output_calib_dir, exist_ok=True)
    
    create_calib_files(
        dataroot=args.dataroot,
        version=args.version,
        output_calib_dir=args.output_calib_dir
    )

