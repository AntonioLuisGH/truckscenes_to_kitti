#
# Module:       process_dataset.py
# Description:  Main script to orchestrate the entire ManTruckScenes to KITTI
#               conversion process. This script calls functions from the
#               other 'create_*' modules.
#
# Author:       Antonio, Emil, Gustav, Morten
# Version:      1.0
#

import sys
import sysconfig
import os

try:
    # Find the 'site-packages' directory for the current Python interpreter
    site_packages = sysconfig.get_paths()["purelib"]
    # Add it to the system path if it's not already there
    if site_packages not in sys.path:
        sys.path.insert(0, site_packages)
except Exception as e:
    print(f"Warning: Could not dynamically add site-packages to path: {e}")

from pathlib import Path
import argparse

# Now that the path is fixed, these imports should work.
try:
    from create_label_files import create_label_files
    from create_calib_files import create_calib_files
    from create_image_files import create_image_files
    from create_velodyne_files import create_velodyne_files
except ImportError as e:
    print(f"\nError: Could not import necessary modules. {e}")
    print("Please ensure all scripts (create_label_files.py, create_calib_files.py, etc.) are in the same directory.")
    sys.exit(1)

def main():
    parser = argparse.ArgumentParser(
        description="Convert ManTruckScenes dataset to KITTI format."
    )
    parser.add_argument(
        "--dataroot",
        type=str,
        required=True,
        help="Path to the root of your man-truckscenes dataset (e.g., ./man-truckscenes).",
    )
    parser.add_argument(
        "--version",
        type=str,
        required=True,
        help="The dataset version to load (e.g., 'v1.0-mini' or 'v1.0-trainval').",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        required=True,
        help="Directory to save the converted KITTI-format dataset.",
    )
    args = parser.parse_args()

    # Create the main KITTI directory structure
    dataroot_path = Path(args.dataroot)
    output_path = Path(args.output_dir)
    training_path = output_path / "training"

    # We define only the final paths that the sequential scripts expect.
    # The 'image' and 'label' scripts point directly to 'training_path'.
    calib_dir = training_path / "calib"
    velodyne_dir = training_path / "velodyne"
    
    # We create only the directories that the sequential scripts do not create.
    # We assume that 'training_path' will be created with 'parents=True' if it does not exist.
    for p in [calib_dir, velodyne_dir]:
        p.mkdir(parents=True, exist_ok=True)
    
    # Make sure the main 'training' directory also exists.
    training_path.mkdir(parents=True, exist_ok=True)
    
    print(f"Created directory structure at: {training_path}")

    # --- 1. Create Label Files ---
    print("\n--- Starting: 1. Create Label Files ---")
    try:
        # The sequential label script points to '.../training', not to '.../training/label_2'.
        create_label_files(
            dataroot=args.dataroot,
            version=args.version,
            output_label_dir=training_path  # Changed from label_dir to training_path
        )
        # --- END MODIFICATION ---
        print("--- Finished: 1. Create Label Files ---")
    except Exception as e:
        print(f"\n--- ERROR during Label creation: {e} ---")
        import traceback
        traceback.print_exc()

    # --- 2. Create Calibration Files ---
    print("\n--- Starting: 2. Create Calibration Files ---")
    try:
        # This call was already correct.
        create_calib_files(
            dataroot=args.dataroot,
            version=args.version,
            output_calib_dir=calib_dir
        )
        print("--- Finished: 2. Create Calibration Files ---")
    except Exception as e:
        print(f"\n--- ERROR during Calibration creation: {e} ---")
        import traceback
        traceback.print_exc()

    # --- 3. Create Image Files ---
    print("\n--- Starting: 3. Create Image Files ---")
    try:
        # The sequential image script points to '.../training', not to '.../training/image_2'.
        create_image_files(
            dataroot=args.dataroot,
            version=args.version,
            output_image_dir=training_path # Changed from image_dir to training_path
        )
        print("--- Finished: 3. Create Image Files ---")
    except Exception as e:
        print(f"\n--- ERROR during Image creation: {e} ---")
        import traceback
        traceback.print_exc()

    # --- 4. Create Velodyne Files ---
    print("\n--- Starting: 4. Create Velodyne Files ---")
    try:
        # Specific path instead of args.dataroot.
        velodyne_dataroot = dataroot_path / "samples" / "LIDAR_RIGHT"
        
        create_velodyne_files(
            dataroot=str(velodyne_dataroot), # Specific path instead of args.dataroot
            version=args.version,
            output_velodyne_dir=velodyne_dir
        )

        print("--- Finished: 4. Create Velodyne Files ---")
    except Exception as e:
        print(f"\n--- ERROR during Velodyne creation: {e} ---")
        import traceback
        traceback.print_exc()

    print("\n--- Full Dataset Conversion Complete ---")
    print(f"Output saved to: {training_path}")

if __name__ == "__main__":
    main()
