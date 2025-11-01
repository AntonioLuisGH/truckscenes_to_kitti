# KITTI Conversion Pipeline for ManTruckScenes

Convert the ManTruckScenes dataset into the KITTI format with this collection of Python scripts.

## File Structure

| File | Description |
|------|-------------|
| `process_dataset.py` | Main script that orchestrates the entire conversion |
| `create_label_files.py` | Generates label_2 files |
| `create_calib_files.py` | Generates calib files |
| `create_image_files.py` | Generates image_2 files |
| `create_velodyne_files.py` | Generates velodyne files |
| `requirements.txt` | List of required Python packages |

## How to Use

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Run the Main Script

Simply run `process_dataset.py` - it will handle everything automatically:

```bash
python process_dataset.py \
    --dataroot /path/to/your/man-truckscenes \
    --version v1.0-mini \
    --output-dir /path/to/your/new_kitti_dataset
```

## Output Structure

The script will create the following directory structure:

```
/path/to/your/new_kitti_dataset/
└── training/
    ├── calib/
    │   ├── 000000.txt
    │   └── ...
    ├── image_2/
    │   ├── 000000.png
    │   └── ...
    ├── label_2/
    │   ├── 000000.txt
    │   └── ...
    └── velodyne/
        ├── 000000.bin
        └── ...
```