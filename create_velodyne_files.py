#
# Module:       create_velodyne_files.py
# Description:  .pcd to .bin converter, compatible with process_dataset.py
#
# Author:       Yuseung Na (ys.na0220@gmail.com)
#               (Modified for compatibility)
# Version:      1.0
#

import numpy as np
import os
import errno  # Required for EEXIST error checking
import argparse # Added for standalone execution
from pypcd_imp import pypcd
import csv
from tqdm import tqdm

def create_velodyne_files(dataroot, version, output_velodyne_dir):
    """
    Converts .pcd files from a source directory to .bin files in
    KITTI format (000000.bin, 000001.bin, etc.)

    Args:
        dataroot (str): Path to the root directory containing .pcd files.
                        (This replaces the old 'pcd_path').
        version (str): The dataset version (e.g., 'v1.0-mini').
                       (This module does not use this argument, but
                       it is required by the calling script).
        output_velodyne_dir (str): Path to the destination directory
                                   for the .bin files (e.g., .../training/velodyne).
    """

    # --- Map new arguments to old variables ---
    # We assume 'dataroot' is the source directory for PCDs.
    pcd_path = dataroot
    # 'output_velodyne_dir' is the output directory.
    bin_path = output_velodyne_dir

    print(f"Searching for .pcd files in: {pcd_path}")

    ## Find all pcd files
    pcd_files = []
    for (path, dir, files) in os.walk(pcd_path):
        for filename in files:
            ext = os.path.splitext(filename)[-1]
            if ext == '.pcd':
                # Use os.path.join for cross-OS compatibility
                pcd_files.append(os.path.join(path, filename))

    ## Sort pcd files by file name
    pcd_files.sort()

    if not pcd_files:
        print(f"Warning: No .pcd files found in {pcd_path}. Skipping Velodyne creation.")
        return

    print(f"Found {len(pcd_files)} .pcd files.")
    print("Finished loading point clouds!")

    ## Make bin_path directory
    try:
        if not (os.path.isdir(bin_path)):
            os.makedirs(os.path.join(bin_path))
    except OSError as e:
        if e.errno != errno.EEXIST:
            print ("Failed to create directory!!!!!")
            raise

    ## Generate csv meta file
    csv_file_path = os.path.join(bin_path, "meta.csv")
    try:
        csv_file = open(csv_file_path, "w", newline='') # Open in 'w' mode
        meta_file = csv.writer(
            csv_file, delimiter=",", quotechar="|", quoting=csv.QUOTE_MINIMAL
        )
        ## Write csv meta file header
        meta_file.writerow(
            [
                "pcd file name",
                "bin file name",
            ]
        )
        print("Generated csv meta file.")
    except IOError as e:
        print(f"Error writing meta.csv: {e}")
        # Continue even if meta.csv fails
        pass

    ## Converting Process
    print(f"Starting conversion... Output to: {bin_path}")
    seq = 0
    for pcd_file in tqdm(pcd_files):
        ## Get pcd file
        try:
            pc = pypcd.PointCloud.from_path(pcd_file)

            ## Generate bin file name
            # This already generates the 000000.bin, 000001.bin format
            bin_file_name = "{:06d}.bin".format(seq)
            bin_file_path = os.path.join(bin_path, bin_file_name)
            
            ## Get data from pcd (x, y, z, intensity)
            np_x = (np.array(pc.pc_data['x'], dtype=np.float32)).astype(np.float32)
            np_y = (np.array(pc.pc_data['y'], dtype=np.float32)).astype(np.float32)
            np_z = (np.array(pc.pc_data['z'], dtype=np.float32)).astype(np.float32)
            
            # Check if 'intensity' field exists
            if 'intensity' in pc.pc_data.dtype.names:
                np_i = (np.array(pc.pc_data['intensity'], dtype=np.float32)).astype(np.float32) / 256.0
            else:
                # If no intensity, create a field of zeros
                np_i = np.zeros_like(np_x, dtype=np.float32)

            ## Stack all data
            # KITTI format requires [x, y, z, intensity]
            points_32 = np.transpose(np.vstack((np_x, np_y, np_z, np_i)))

            ## Save bin file
            points_32.tofile(bin_file_path)

            ## Write csv meta file (if open)
            if 'csv_file' in locals() and not csv_file.closed:
                meta_file.writerow(
                    [os.path.split(pcd_file)[-1], bin_file_name]
                )

            seq = seq + 1
        
        except Exception as e:
            print(f"Error processing file {pcd_file}: {e}")
            print("Skipping this file.")

    if 'csv_file' in locals() and not csv_file.closed:
        csv_file.close() # Close the file at the end
    
    print("Conversion Finished!")

# This block allows the script to be run standalone
if __name__ == "__main__":
    ## Add parser
    parser = argparse.ArgumentParser(description="Convert .pcd to .bin")
    parser.add_argument(
        "--dataroot",
        help="Path to the root of your dataset (e.g., ./man-truckscenes).",
        type=str,
        required=True
    )
    parser.add_argument(
        "--version",
        help="The dataset version (e.g., 'v1.0-mini').",
        type=str,
        required=True
    )
    parser.add_argument(
        "--output_velodyne_dir",
        help="Directory to save the converted .bin files.",
        type=str,
        required=True
    )
    args = parser.parse_args()

    print("--- Running create_velodyne_files.py as standalone script ---")
    
    # Call the main function with the provided arguments
    create_velodyne_files(
        dataroot=args.dataroot,
        version=args.version,
        output_velodyne_dir=args.output_velodyne_dir
    )
    
    print("--- Standalone script finished ---")