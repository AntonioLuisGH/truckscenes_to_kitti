import os
import json
from typing import List, Tuple, Dict
import numpy as np
from pyquaternion import Quaternion
from tqdm import tqdm
import argparse
import os.path as osp

# --- truckscenes-devkit imports ---
# Make sure to install with: pip install truckscenes-devkit pyquaternion numpy tqdm
from truckscenes import TruckScenes
# ------------------------------------------------------
from nuscenes.utils.data_classes import Box # Keep using nuscenes Box for now
from nuscenes.utils.geometry_utils import view_points, box_in_image, BoxVisibility
# ---------------------------------
# A mapping from nuScenes/TruckScenes category names to KITTI class names
# You can expand this mapping based on your 'category.json'
# (Copied from truckscenes-devkit tutorial categories + previous mapping)
NUSCENES_TO_KITTI_CLS = {
    "vehicle.truck": "Truck",
    "vehicle.car": "Car",
    "human.pedestrian": "Pedestrian", # General pedestrian
    "vehicle.bicycle": "Cyclist",
    "vehicle.motorcycle": "Cyclist",
    # Specific Pedestrian types -> Pedestrian
    "human.pedestrian.adult": "Pedestrian",
    "human.pedestrian.child": "Pedestrian",
    "human.pedestrian.construction_worker": "Pedestrian",
    "human.pedestrian.police_officer": "Pedestrian",
    # Map others to DontCare or specific KITTI classes if appropriate
    "animal": "DontCare",
    "human.pedestrian.personal_mobility": "DontCare",
    "human.pedestrian.stroller": "DontCare",
    "human.pedestrian.wheelchair": "DontCare",
    "movable_object.barrier": "DontCare",
    "movable_object.debris": "DontCare",
    "movable_object.pushable_pullable": "DontCare",
    "movable_object.trafficcone": "DontCare",
    "static_object.bicycle_rack": "DontCare",
    "static_object.bollard": "DontCare",
    "static_object.construction_material": "DontCare",
    "static_object.traffic_light": "DontCare",
    "static_object.traffic_sign" : "DontCare", # KITTI usually doesn't label static signs this way
    "vehicle.bus.bendy": "DontCare", # Or map to 'Bus' if needed, KITTI doesn't have it standard
    "vehicle.bus.rigid": "DontCare", # Or map to 'Bus'
    "vehicle.construction": "DontCare", # Or map to Van/Truck?
    "vehicle.ego_trailer": "DontCare", # Ego vehicle parts usually excluded
    "vehicle.emergency.ambulance": "DontCare", # Or map to Van/Car?
    "vehicle.emergency.police": "DontCare", # Or map to Car?
    "vehicle.other": "DontCare",
    "vehicle.trailer": "DontCare", # Or map to 'Truck'/'Trailer'? KITTI has 'Trailer' sometimes
    "vehicle.train": "DontCare",
}


def get_kitti_line(nusc: TruckScenes, # Changed type hint
                   sample: Dict,
                   ann_token: str,
                   lidar_data: Dict,
                   cam_data: Dict) -> str:
    """
    Converts a single TruckScenes/nuScenes annotation into a single line of KITTI format.
    """
    # Defensive checks for missing data
    if not lidar_data or not cam_data:
        # print(f"Error: Missing lidar_data or cam_data for ann_token {ann_token}. Returning DontCare.") # Reduced verbosity
        return "DontCare -1 -1 -10.0 0.00 0.00 0.00 0.00 -1.00 -1.00 -1.00 -1000.00 -1000.00 -1000.00 -10.00" # KITTI DontCare defaults

    try:
        # Use nusc.get, assuming TruckScenes inherits or implements it similarly
        ann = nusc.get('sample_annotation', ann_token)
        # Add check if ann is valid
        if not isinstance(ann, dict):
            # print(f"Error: Fetched annotation for token {ann_token} is not a dictionary: {ann}. Skipping.") # Reduced verbosity
            return None
        instance_token = ann.get('instance_token')
        if not instance_token:
            # print(f"Error: Annotation {ann_token} missing 'instance_token'. Skipping.") # Reduced verbosity
            return None
        instance = nusc.get('instance', instance_token)
        if not isinstance(instance, dict):
            # print(f"Error: Fetched instance for token {instance_token} is not a dictionary: {instance}. Skipping.") # Reduced verbosity
            return None
        category_token = instance.get('category_token')
        if not category_token:
             # print(f"Error: Instance {instance_token} missing 'category_token'. Skipping.") # Reduced verbosity
             return None
        category = nusc.get('category', category_token)
        if not isinstance(category, dict) or 'name' not in category:
            # print(f"Error: Fetched category for token {category_token} is invalid: {category}. Skipping.") # Reduced verbosity
            return None
        category_name = category['name']

    except KeyError as e:
        # Added more specific error handling
        table_name = str(e).split("'")[1] if len(str(e).split("'")) > 1 else 'unknown_table'
        missing_token = 'N/A'
        # Safely access ann and instance only if they are dictionaries
        if isinstance(ann, dict):
             instance_safe = nusc.get('instance', ann['instance_token']) if 'instance_token' in ann else None
             missing_token = ann.get(f'{table_name}_token', 'N/A')
             if table_name == 'category' and isinstance(instance_safe, dict):
                  missing_token = instance_safe.get('category_token', 'N/A')
        # print(f"Error accessing TruckScenes table '{table_name}' for token '{missing_token}' (linked from ann_token {ann_token}). Skipping annotation.") # Reduced verbosity
        return None # Indicate failure
    except Exception as e: # Catch other potential errors during get
        print(f"Unexpected error getting record for ann_token {ann_token}: {type(e).__name__} {e}. Skipping annotation.")
        return None

    # 1. Get KITTI class name
    kitti_cls = NUSCENES_TO_KITTI_CLS.get(category_name, "DontCare")

    # 2. Create the nuScenes Box object in the GLOBAL frame
    try:
        # Check if required fields exist and are valid numbers
        if not all(k in ann for k in ['translation', 'size', 'rotation']):
             raise ValueError("Missing required keys in annotation")
        if not (isinstance(ann['translation'], list) and len(ann['translation']) == 3 and all(isinstance(x, (int, float)) for x in ann['translation'])):
             raise ValueError(f"Invalid translation format: {ann['translation']}")
        if not (isinstance(ann['size'], list) and len(ann['size']) == 3 and all(isinstance(x, (int, float)) for x in ann['size'])):
             raise ValueError(f"Invalid size format: {ann['size']}")
        if not (isinstance(ann['rotation'], list) and len(ann['rotation']) == 4 and all(isinstance(x, (int, float)) for x in ann['rotation'])):
             raise ValueError(f"Invalid rotation format: {ann['rotation']}")

        box = Box(ann['translation'], ann['size'], Quaternion(ann['rotation']))
    except ValueError as e:
        # print(f"Error creating Box for ann_token {ann_token}: {e}. Skipping annotation.") # Reduced verbosity
        return None # Indicate failure
    except Exception as e: # Catch other errors like Quaternion init failure
        print(f"Unexpected error creating Box for ann_token {ann_token}: {type(e).__name__} {e}. Skipping annotation.")
        return None

    # 3. Transform box from GLOBAL to EGO VEHICLE frame
    try:
        lidar_ego_pose_token = lidar_data.get('ego_pose_token')
        if not lidar_ego_pose_token: raise KeyError('ego_pose_token missing in lidar_data')
        ego_pose_rec = nusc.get('ego_pose', lidar_ego_pose_token)
        if not isinstance(ego_pose_rec, dict): raise ValueError("ego_pose record is not a dictionary")
        # Validate ego pose contents
        if not all(k in ego_pose_rec for k in ['translation', 'rotation']): raise ValueError("Missing keys in ego_pose")
        if not (isinstance(ego_pose_rec['translation'], list) and len(ego_pose_rec['translation']) == 3): raise ValueError("Invalid ego_pose translation")
        if not (isinstance(ego_pose_rec['rotation'], list) and len(ego_pose_rec['rotation']) == 4): raise ValueError("Invalid ego_pose rotation")

        ego_translation = np.array(ego_pose_rec['translation'])
        ego_rotation = Quaternion(ego_pose_rec['rotation'])
    except KeyError as e:
        # print(f"Error getting ego_pose token '{lidar_data.get('ego_pose_token','N/A')}' (from lidar_data {lidar_data.get('token','N/A')}): {e}. Skipping annotation.") # Reduced verbosity
        return None
    except ValueError as e: # Catch invalid format
         # print(f"Error processing ego_pose record '{lidar_data.get('ego_pose_token','N/A')}': {e}. Skipping annotation.") # Reduced verbosity
         return None
    except Exception as e: # Catch other errors like Quaternion init
        print(f"Unexpected error processing ego_pose for ann {ann_token}: {type(e).__name__} {e}. Skipping.")
        return None
    box.translate(-ego_translation)
    box.rotate(ego_rotation.inverse)


    # 4. Transform box from EGO VEHICLE to LIDAR SENSOR frame
    try:
        lidar_cs_token = lidar_data.get('calibrated_sensor_token')
        if not lidar_cs_token: raise KeyError('calibrated_sensor_token missing in lidar_data')
        cs_lidar_rec = nusc.get('calibrated_sensor', lidar_cs_token)
        if not isinstance(cs_lidar_rec, dict): raise ValueError("calibrated_sensor record is not a dictionary")
        # Validate cs contents
        if not all(k in cs_lidar_rec for k in ['translation', 'rotation']): raise ValueError("Missing keys in calibrated_sensor")
        if not (isinstance(cs_lidar_rec['translation'], list) and len(cs_lidar_rec['translation']) == 3): raise ValueError("Invalid calibrated_sensor translation")
        if not (isinstance(cs_lidar_rec['rotation'], list) and len(cs_lidar_rec['rotation']) == 4): raise ValueError("Invalid calibrated_sensor rotation")

        lidar_translation = np.array(cs_lidar_rec['translation'])
        lidar_rotation = Quaternion(cs_lidar_rec['rotation'])
    except KeyError as e:
        # print(f"Error getting calibrated_sensor token '{lidar_data.get('calibrated_sensor_token','N/A')}' (from lidar_data {lidar_data.get('token','N/A')}): {e}. Skipping annotation.") # Reduced verbosity
        return None
    except ValueError as e: # Catch invalid format
         # print(f"Error processing calibrated_sensor record '{lidar_data.get('calibrated_sensor_token','N/A')}': {e}. Skipping annotation.") # Reduced verbosity
         return None
    except Exception as e: # Catch other errors like Quaternion init
        print(f"Unexpected error processing calibrated_sensor for ann {ann_token}: {type(e).__name__} {e}. Skipping.")
        return None

    box.translate(-lidar_translation)
    box.rotate(lidar_rotation.inverse)


    # At this point, `box` should be in the specified LIDAR SENSOR coordinate system.
    # nuScenes/TruckScenes LiDAR (x-fwd, y-left, z-up) matches KITTI LiDAR.

    # 5. Get 3D box parameters for KITTI
    # KITTI: [h, w, l]
    # nuScenes: [w, l, h]
    # So: h=box.wlh[2], w=box.wlh[0], l=box.wlh[1]
    # Add check for valid wlh
    if not hasattr(box, 'wlh') or box.wlh is None or len(box.wlh) != 3 or not all(isinstance(d, (float, int)) for d in box.wlh):
         # print(f"Warning: Invalid box.wlh {getattr(box, 'wlh', 'N/A')} for ann_token {ann_token}. Setting to DontCare.") # Reduced verbosity
         kitti_cls = "DontCare"
         dims = [-1.0, -1.0, -1.0] # Default invalid dims
    else:
        dims = [box.wlh[2], box.wlh[0], box.wlh[1]]
        # Check for invalid dimensions (e.g., zero or negative)
        if any(d <= 0 for d in dims):
             # print(f"Warning: Non-positive dimensions {dims} for ann_token {ann_token}. Setting to DontCare.") # Reduced verbosity
             kitti_cls = "DontCare"
             dims = [-1.0, -1.0, -1.0] # Use default invalid for DontCare


    # KITTI: [x, y, z] (center of box bottom in lidar frame)
    # nuScenes: [x, y, z] (center of box in lidar frame)
    # We need to adjust z from box center to box bottom
    # Add check for valid center
    if not hasattr(box, 'center') or box.center is None or len(box.center) != 3 or not all(isinstance(c, (float, int)) for c in box.center):
        # print(f"Warning: Invalid box.center {getattr(box, 'center', 'N/A')} for ann_token {ann_token}. Setting to DontCare.") # Reduced verbosity
        loc = [-1000.0, -1000.0, -1000.0] # Default invalid loc
        kitti_cls = "DontCare"
    elif kitti_cls == "DontCare": # If already DontCare, set default loc
        loc = [-1000.0, -1000.0, -1000.0]
    else:
        # Only adjust z if dimensions are valid (dims[0] is height)
        z_adjust = dims[0] / 2 if dims[0] > 0 else 0
        loc = [box.center[0], box.center[1], box.center[2] - z_adjust]


    # KITTI: ry (rotation around z-axis in LiDAR frame)
    # nuScenes: yaw is around z-axis.
    # We need to adjust the angle definition.
    # Add check for valid orientation
    if not hasattr(box, 'orientation') or not hasattr(box.orientation, 'yaw_pitch_roll') or box.orientation.yaw_pitch_roll is None:
         # print(f"Warning: Invalid box.orientation for ann_token {ann_token}. Setting to DontCare.") # Reduced verbosity
         ry = -10.0 # Default invalid rotation
         kitti_cls = "DontCare"
    elif kitti_cls == "DontCare": # If already DontCare, set default ry
        ry = -10.0
    else:
        # A common conversion is:
        yaw = box.orientation.yaw_pitch_roll[0]
        if yaw is None: # Add check if yaw itself is None
             # print(f"Warning: Yaw component of orientation is None for ann_token {ann_token}. Setting to DontCare.") # Reduced verbosity
             ry = -10.0
             kitti_cls = "DontCare"
        else:
            # Conversion used in nuscenes-devkit export_kitti.py
            ry = -yaw - (np.pi / 2) # Matches common implementations
            ry = (ry + np.pi) % (2 * np.pi) - np.pi # normalize to [-pi, pi]


    # --- 2D Bounding Box Calculation ---
    bbox_2d = [0.0, 0.0, 0.0, 0.0] # Initialize default
    alpha = -10.0 # Initialize default alpha
    box_cam = None # Initialize box_cam
    # Use KITTI defaults for DontCare for truncated/occluded
    truncated = -1.0 if kitti_cls == "DontCare" else 0.0
    occluded = -1 if kitti_cls == "DontCare" else 0


    try:
        cam_cs_token = cam_data.get('calibrated_sensor_token')
        if not cam_cs_token: raise KeyError('calibrated_sensor_token missing in cam_data')
        cs_cam_rec = nusc.get('calibrated_sensor', cam_cs_token)
        if not isinstance(cs_cam_rec, dict): raise ValueError("calibrated_sensor record for camera is not a dictionary")

        # Check if camera_intrinsic exists and is the correct shape
        # Allow empty list as it signifies non-camera sensor in nuscenes
        if 'camera_intrinsic' not in cs_cam_rec:
            raise ValueError("camera_intrinsic key missing")
        cam_intrinsic_raw = cs_cam_rec['camera_intrinsic']
        if not cam_intrinsic_raw: # Empty list case
             # This means the cam_data record might be for a non-camera? Should not happen if CAM_SENSOR is correct.
             # print(f"Warning: calibrated_sensor {cam_cs_token} has empty camera_intrinsic. Cannot project 2D box.") # Reduced verbosity
             raise ValueError("Empty camera_intrinsic")
        if not isinstance(cam_intrinsic_raw, list) or len(cam_intrinsic_raw) != 3 or not all(isinstance(row, list) and len(row)==3 for row in cam_intrinsic_raw):
             raise ValueError(f"Malformed camera_intrinsic: {cam_intrinsic_raw}")

        cam_intrinsic = np.array(cam_intrinsic_raw)
        cam_translation = np.array(cs_cam_rec['translation'])
        cam_rotation = Quaternion(cs_cam_rec['rotation'])

        cam_ego_pose_token = cam_data.get('ego_pose_token')
        if not cam_ego_pose_token: raise KeyError('ego_pose_token missing in cam_data')
        ego_pose_cam_rec = nusc.get('ego_pose', cam_ego_pose_token)
        if not isinstance(ego_pose_cam_rec, dict): raise ValueError("ego_pose record for camera is not a dictionary")
        ego_translation_cam = np.array(ego_pose_cam_rec['translation'])
        ego_rotation_cam = Quaternion(ego_pose_cam_rec['rotation'])

        # --- Proceed with 2D calculation only if camera data is valid ---
        if kitti_cls != "DontCare": # Only calculate 2D box if we still have a valid class
            # Create a new box object for camera projection (start from global again)
            try:
                # Re-check annotation validity before creating box_cam
                if not all(k in ann for k in ['translation', 'size', 'rotation']): raise ValueError("Missing keys in ann for box_cam")
                box_cam = Box(ann['translation'], ann['size'], Quaternion(ann['rotation']))
            except ValueError as e:
                # print(f"Error creating Box for cam projection (ann_token {ann_token}): {e}. Setting bbox/alpha defaults.") # Reduced verbosity
                # Don't set kitti_cls to DontCare here, just default 2D info
                bbox_2d = [0.0, 0.0, 0.0, 0.0]
                alpha = -10.0
                truncated = -1.0 # Indicate issue
                occluded = -1


            if box_cam is not None: # Check if box_cam was created successfully
                # Transform from GLOBAL to EGO (for camera timestamp)
                box_cam.translate(-ego_translation_cam)
                box_cam.rotate(ego_rotation_cam.inverse)

                # Transform from EGO to CAMERA
                box_cam.translate(-cam_translation)
                box_cam.rotate(cam_rotation.inverse)

                # Check image size
                imsize = (cam_data.get('width', 0), cam_data.get('height', 0))
                if not isinstance(imsize[0], (int, float)) or not isinstance(imsize[1], (int, float)) or imsize[0] <= 0 or imsize[1] <= 0:
                     # print(f"Warning: Invalid image size {imsize} for cam_data {cam_data.get('token', 'N/A')}. Cannot project 2D box.") # Reduced verbosity
                     bbox_2d = [0.0, 0.0, 0.0, 0.0]
                     alpha = -10.0
                     truncated = -1.0
                     occluded = -1

                # Check if box is in front of camera and visible (using nuscenes-devkit function)
                # BoxVisibility.ANY means any part of the box is in the image frustum
                elif not box_in_image(box_cam, cam_intrinsic, imsize, vis_level=BoxVisibility.ANY):
                     bbox_2d = [0.0, 0.0, 0.0, 0.0]
                     alpha = -10.0
                     truncated = 0.99 # Indicate likely truncated if not in image
                     occluded = 3 # Indicate likely occluded if not in image

                else:
                     # Project 3D corners to 2D image
                    corners_3d_cam = box_cam.corners() # 3x8 points in camera frame
                    corners_2d_coords = view_points(corners_3d_cam, cam_intrinsic, normalize=True) # Project to image plane (x,y,depth)

                    # Get min/max 2D coordinates and clip to image boundaries
                    min_u = max(0.0, float(np.min(corners_2d_coords[0, :]))) # x-coordinates (width)
                    max_u = min(float(imsize[0]), float(np.max(corners_2d_coords[0, :])))
                    min_v = max(0.0, float(np.min(corners_2d_coords[1, :]))) # y-coordinates (height)
                    max_v = min(float(imsize[1]), float(np.max(corners_2d_coords[1, :])))

                    # Check for collapsed box after projection/clipping
                    epsilon = 1.0 # Use 1 pixel threshold?
                    if (max_u - min_u) < epsilon or (max_v - min_v) < epsilon:
                        bbox_2d = [0.0, 0.0, 0.0, 0.0]
                        alpha = -10.0
                        truncated = 0.99 # Likely truncated if box collapses
                        occluded = 3
                    else:
                        bbox_2d = [min_u, min_v, max_u, max_v] # [x1, y1, x2, y2]

                        # Valid 2D box, calculate alpha (observation angle)
                        # Alpha = rotation_y - atan2(center_x, center_z) in CAMERA frame
                        if not hasattr(box_cam, 'center') or box_cam.center is None or len(box_cam.center) != 3:
                             # print(f"Warning: Invalid box_cam.center for alpha calculation (ann {ann_token}). Using default alpha.") # Reduced verbosity
                             alpha = -10.0
                        else:
                            center_cam = box_cam.center # Already in camera frame
                            # Ensure ry is valid before calculating alpha
                            if ry != -10.0:
                                alpha = ry - np.arctan2(center_cam[0], center_cam[2])
                                # Normalize alpha to [-pi, pi]
                                alpha = (alpha + np.pi) % (2 * np.pi) - np.pi
                            else:
                                alpha = -10.0 # ry was invalid, so alpha is too

                        # Placeholder truncated/occluded - KITTI definitions are complex
                        truncated = 0.0 # Assume not truncated if box projected ok
                        occluded = 0 # Assume visible if box projected ok

    except KeyError as e:
        # print(f"Error getting camera calibration or ego pose token '{e}' (from cam_data {cam_data.get('token','N/A')}). Skipping 2D box calculation.") # Reduced verbosity
        # Keep 3D if valid, default 2D/alpha
        bbox_2d = [0.0, 0.0, 0.0, 0.0]
        alpha = -10.0
        truncated = -1.0 # Indicate issue
        occluded = -1
    except ValueError as e: # Catch issues with intrinsic format etc.
        # print(f"Error processing camera data for {cam_data.get('token','N/A')}: {e}. Skipping 2D box calculation.") # Reduced verbosity
        bbox_2d = [0.0, 0.0, 0.0, 0.0]
        alpha = -10.0
        truncated = -1.0
        occluded = -1
    except Exception as e: # Catch unexpected errors during 2D calc (e.g., in view_points)
        print(f"Unexpected error during 2D box calculation for ann {ann_token}: {type(e).__name__} {e}. Skipping 2D part.")
        # Keep 3D info if valid, but default 2D/alpha
        bbox_2d = [0.0, 0.0, 0.0, 0.0]
        alpha = -10.0
        truncated = -1.0
        occluded = -1


    # If the class ended up as DontCare, force KITTI defaults for everything
    if kitti_cls == "DontCare":
        bbox_2d = [0.0, 0.0, 0.0, 0.0]
        dims = [-1.0, -1.0, -1.0]
        loc = [-1000.0, -1000.0, -1000.0]
        ry = -10.0
        alpha = -10.0
        truncated = -1.0 # Use -1 for DontCare as per KITTI format notes
        occluded = -1 # Use -1 for DontCare


    # 7. Assemble the final KITTI string
    # Format: Class trunc occ alpha x1 y1 x2 y2 h w l x y z ry
    line = (
        f"{kitti_cls} {truncated:.2f} {occluded} {alpha:.2f} "
        f"{bbox_2d[0]:.2f} {bbox_2d[1]:.2f} {bbox_2d[2]:.2f} {bbox_2d[3]:.2f} "
        f"{dims[0]:.2f} {dims[1]:.2f} {dims[2]:.2f} "
        f"{loc[0]:.2f} {loc[1]:.2f} {loc[2]:.2f} {ry:.2f}"
    )

    return line

def convert_dataset(dataroot: str, version: str, output_label_dir: str):
    """
    Main conversion function.
    Iterates through scenes and samples chronologically.
    """
    print(f"Loading TruckScenes dataset version {version} from {dataroot}...")
    try:
        nusc = TruckScenes(version=version, dataroot=dataroot, verbose=True)
        # --- MODIFIED: Check for tables needed for labels (calibrated_sensor is still needed) ---
        if not all(hasattr(nusc, table) for table in ['sample', 'scene', 'calibrated_sensor']):
            raise RuntimeError("TruckScenes object initialized but missing essential tables (sample, scene, calibrated_sensor). Check dataroot and version.")
    except Exception as e:
        print(f"FATAL: Failed to initialize TruckScenes object: {e}")
        import traceback
        traceback.print_exc() 
        return
    # ---------------------------------------------

    # Define which sensors to use as the reference
    LIDAR_SENSOR = 'LIDAR_RIGHT'
    CAM_SENSOR = 'CAMERA_RIGHT_FRONT' 

    # Create output directories
    label_output_label_dir = os.path.join(output_label_dir, "label_2")
    os.makedirs(label_output_label_dir, exist_ok=True)

    # -- Build a chronologically sorted list of scenes --
    if not isinstance(nusc.scene, list) or not nusc.scene:
         print(f"FATAL: nusc.scene table not loaded or empty. Cannot sort scenes chronologically.")
         return
         
    if not isinstance(nusc.sample, list) or not nusc.sample:
         print(f"FATAL: nusc.sample table not loaded or empty. Cannot get timestamps.")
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
    print(f"Built timestamp map for {len(sample_ts_map)} samples.")
    
    # 2. Helper function to get a scene's start timestamp
    def get_scene_timestamp(scene):
        """Helper to get timestamp of a scene's first sample."""
        first_token = scene.get('first_sample_token')
        if not first_token:
            return float('inf') # Put scenes with no samples last
        
        ts = sample_ts_map.get(first_token)
        if ts is None:
             print(f"Warning: Could not find timestamp for first_sample_token {first_token} (scene {scene.get('token')}).")
             return float('inf') # Put scenes with missing sample data last
        return ts

    # 3. Sort all scenes directly by their first sample's timestamp
    try:
        sorted_scenes = sorted(nusc.scene, key=get_scene_timestamp)
    except Exception as e:
        print(f"FATAL: Error sorting scenes by timestamp: {e}. Aborting.")
        return
    
    print(f"Total scenes to process in chronological order: {len(sorted_scenes)}")
    # --- END SORTING LOGIC ---


    print(f"Converting annotations and saving to {label_output_label_dir}...")

    # Iterate through all samples in the dataset
    processed_samples = 0
    skipped_samples = 0
    file_index = 0 
    
    first_sample_printed = False 

    # --- Iterate through the new 'sorted_scenes' list ---
    for scene in tqdm(sorted_scenes, desc="Processing Scenes"):
        
        current_sample_token = scene.get('first_sample_token')
        if not current_sample_token:
            print(f"Warning: Scene {scene.get('token', 'N/A')} has no 'first_sample_token'. Skipping scene.")
            continue

        # Loop through samples in this scene chronologically
        while current_sample_token:
            
            # --- Get the sample record ---
            try:
                sample = nusc.get('sample', current_sample_token)
                if not isinstance(sample, dict):
                     raise ValueError(f"Fetched sample for token {current_sample_token} is not a dictionary.")
            except Exception as e:
                print(f"Error getting sample record for token {current_sample_token}: {e}. Stopping this scene.")
                break # Stop processing this scene
            # -----------------------------

            if not first_sample_printed:
                # print("\n--- First valid sample record ---")
                # try:
                #      print(json.dumps(sample, indent=2, default=lambda o: '<not serializable>'))
                # except Exception as e:
                #      print(f"Could not serialize first sample for printing: {e}")
                # print("----------------------------------\n")
                first_sample_printed = True

            # --- Start of sample processing ---
            process_this_sample = True 
            lidar_data = None
            cam_data = None

            if 'data' not in sample or not isinstance(sample.get('data'), dict):
                # print(f"Warning: Sample {sample.get('token', 'N/A')} has missing or invalid 'data' key. Skipping.") 
                process_this_sample = False
            
            elif LIDAR_SENSOR not in sample['data'] or CAM_SENSOR not in sample['data']:
                # print(f"Warning: Sample {sample.get('token', 'N/A')} missing {LIDAR_SENSOR} or {CAM_SENSOR}. Skipping.")
                process_this_sample = False
            
            if process_this_sample:
                try:
                    lidar_token = sample['data'][LIDAR_SENSOR]
                    cam_token = sample['data'][CAM_SENSOR]
                    if not isinstance(lidar_token, str) or not isinstance(cam_token, str):
                         raise TypeError("Sensor tokens are not strings")

                    lidar_data = nusc.get('sample_data', lidar_token)
                    cam_data = nusc.get('sample_data', cam_token)
                    
                    if not isinstance(lidar_data, dict):
                         raise ValueError(f"lidar_data for token {lidar_token} is not a dictionary")
                    if not isinstance(cam_data, dict):
                         raise ValueError(f"cam_data for token {cam_token} is not a dictionary")
                         
                except (KeyError, TypeError, ValueError) as e:
                    # print(f"Error getting/validating sample_data for sample {sample.get('token', 'N/A')}: {e}. Skipping.") 
                    process_this_sample = False
                except Exception as e: 
                    print(f"Unexpected error getting sample_data for sample {sample.get('token', 'N/A')}: {e}. Skipping.")
                    process_this_sample = False

            # --- If all checks passed, generate lines and write file ---
            if process_this_sample:
                kitti_lines = []
                if 'anns' in sample and isinstance(sample['anns'], list):
                    for ann_token in sample['anns']:
                         if not isinstance(ann_token, str):
                             continue
                         try: 
                             kitti_line = get_kitti_line(nusc, sample, ann_token, lidar_data, cam_data)
                             if kitti_line is not None: 
                                 kitti_lines.append(kitti_line)
                         except Exception as e:
                             print(f"CRITICAL: Unexpected error in get_kitti_line for ann {ann_token} in sample {sample.get('token','N/A')}: {type(e).__name__} {e}")
                             import traceback
                             traceback.print_exc() 

                # Write the .txt file using the sequential file_index
                output_filename = os.path.join(label_output_label_dir, f"{file_index:06d}.txt")
                try:
                    with open(output_filename, 'w') as f:
                         f.write("\n".join(kitti_lines))
                    processed_samples += 1
                    file_index += 1 # Increment index ONLY on successful write
                except IOError as e:
                    print(f"Error writing file {output_filename}: {e}")
                    skipped_samples +=1 
                except Exception as e: 
                    print(f"Unexpected error writing file {output_filename}: {e}")
                    skipped_samples += 1
            
            else:
                skipped_samples += 1

            # Advance to the next sample in the scene
            current_sample_token = sample.get('next')
            if not isinstance(current_sample_token, str) or not current_sample_token:
                current_sample_token = None # End of scene
            # --- End of while loop (samples) ---
        # --- End of for loop (scenes) ---

    print(f"\nConversion complete.")
    print(f"Processed {processed_samples} samples (files created).")
    print(f"Skipped {skipped_samples} samples due to missing data or errors.")
    print(f"Labels saved to {label_output_label_dir}.")
    print(f"You will also need to convert the sensor data files (e.g., .pcd) to KITTI's .bin format if required by your model.")
    print(f"This script only converts the labels.")


def create_label_files(dataroot: str, version: str, output_label_dir: str):
    """
    Entry point called from process_dataset.py
    """
    convert_dataset(
        dataroot=dataroot,
        version=version,
        output_label_dir=output_label_dir
    )

def main():
    parser = argparse.ArgumentParser(description="Convert TruckScenes/nuScenes dataset annotations to KITTI format label files.")
    parser.add_argument("--dataroot", type=str, required=True)
    parser.add_argument("--version", type=str, required=True)
    parser.add_argument("--output_label_dir", type=str, required=True)
    args = parser.parse_args()

    create_label_files(
        dataroot=args.dataroot,
        version=args.version,
        output_label_dir=args.output_label_dir
    )

if __name__ == "__main__":
    main()