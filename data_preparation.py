import os
import random
import json
from collections import defaultdict

# --- Configuration Constants (As defined in the Short Answers) ---
DATA_DIR = 'data/qc_images/'
ANNOTATION_FILE = 'data/annotations.json'
OUTPUT_DIR = 'data/processed_splits/'
TARGET_SIZE = (640, 640) # Image resizing dimension
TRAIN_SPLIT = 0.7
VAL_SPLIT = 0.15
TEST_SPLIT = 0.15

# --- Utility Function to Simulate Annotation Parsing ---
def load_and_parse_annotations(annotation_path):
    """
    Simulates loading and parsing complex defect annotations (bounding boxes, class).
    
    Returns:
        tuple: (list of image filenames, dict of defect counts per class)
    """
    print(f"Loading annotations from {annotation_path}...")
    try:
        # Dummy data structure mimicking real-world annotations
        with open(annotation_path, 'r') as f:
            data = json.load(f)
    except FileNotFoundError:
        # Create dummy data if file doesn't exist for demonstration
        print("Annotation file not found. Generating simulated data.")
        data = {}
        defect_types = ['Crack', 'Scratch', 'Contamination', 'Warping', 'None']
        for i in range(1000):
            filename = f'item_{i:04d}.jpg'
            # Assign defects randomly, but ensure 'Crack' and 'Scratch' are rarer
            num_defects = random.choices([0, 1, 2], weights=[0.6, 0.3, 0.1], k=1)[0]
            
            annotations = []
            if num_defects == 0:
                annotations.append({'class': 'None', 'bbox': None})
            else:
                for _ in range(num_defects):
                    # Select a defect type, weighting 'Crack' and 'Scratch' as rarer
                    defect = random.choices(defect_types, weights=[0.1, 0.1, 0.2, 0.1, 0.5], k=1)[0]
                    if defect != 'None':
                         # Dummy bounding box: [x_min, y_min, x_max, y_max]
                        bbox = [random.randint(50, 500), random.randint(50, 500), random.randint(550, 600), random.randint(550, 600)]
                        annotations.append({'class': defect, 'bbox': bbox})

            data[filename] = annotations
            
    # Process data to find class counts for stratification
    image_files = list(data.keys())
    class_map = defaultdict(list)

    for filename, annotations in data.items():
        # Identify the primary (most severe) defect class for stratification
        # If multiple defects, just use the first one found that isn't 'None'
        primary_class = next((a['class'] for a in annotations if a['class'] != 'None'), 'None')
        class_map[primary_class].append(filename)

    print(f"Total images found: {len(image_files)}")
    print(f"Defect distribution (used for stratification): { {k: len(v) for k, v in class_map.items()} }")
    return image_files, class_map

# --- Core Preprocessing & Augmentation Function (Conceptual) ---
def preprocess_and_augment(image_path, target_size, augment=False):
    """
    Simulates the core image preprocessing steps: loading, resizing, and normalization.
    In a real scenario, this would use OpenCV (cv2) or PIL.
    """
    # 1. Image Loading (Simulated by printing)
    # img = cv2.imread(image_path) 
    # if img is None: return None
    
    # 2. Resizing and Normalization (Step 1 in QC SA)
    # img = cv2.resize(img, target_size)
    # normalized_img = img / 255.0

    # 3. Data Augmentation (Step 2 in QC SA)
    if augment:
        # Apply random transformations (e.g., rotation, brightness changes)
        pass # Placeholder for actual augmentation logic
    
    return f"Preprocessed_Data_{os.path.basename(image_path)}" # Return a marker string instead of actual numpy array

# --- Data Splitting Logic (Stratified) ---
def create_stratified_splits(class_map, train_ratio, val_ratio, test_ratio):
    """
    Splits the image files into Train, Validation, and Test sets, stratified by class.
    """
    train_set, val_set, test_set = [], [], []
    
    for defect_class, image_list in class_map.items():
        random.shuffle(image_list)
        total = len(image_list)
        
        # Calculate split indices
        train_end = int(total * train_ratio)
        val_end = train_end + int(total * val_ratio)

        # Apply split
        train_slice = image_list[:train_end]
        val_slice = image_list[train_end:val_end]
        test_slice = image_list[val_end:]
        
        # Add to respective sets
        train_set.extend(train_slice)
        val_set.extend(val_slice)
        test_set.extend(test_slice)

        print(f"Split for '{defect_class}': Train={len(train_slice)}, Val={len(val_slice)}, Test={len(test_slice)}")

    # Ensure final sets are shuffled again
    random.shuffle(train_set)
    random.shuffle(val_set)
    random.shuffle(test_set)

    return train_set, val_set, test_set

# --- Main Execution ---
if __name__ == '__main__':
    # Ensure output directory exists
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # Simulate loading and parsing annotations
    all_images, stratified_classes = load_and_parse_annotations(ANNOTATION_FILE)
    
    # Create the stratified splits
    train_files, val_files, test_files = create_stratified_splits(
        stratified_classes, TRAIN_SPLIT, VAL_SPLIT, TEST_SPLIT
    )

    print("\n--- Split Summary ---")
    print(f"Total Train Images: {len(train_files)}")
    print(f"Total Validation Images: {len(val_files)}")
    print(f"Total Test Images: {len(test_files)}")
    
    # --- Example Preprocessing Pipeline ---
    print("\n--- Running Preprocessing Pipeline on first few files ---")
    
    # Process training data (with augmentation)
    for i in range(min(5, len(train_files))):
        processed_data = preprocess_and_augment(train_files[i], TARGET_SIZE, augment=True)
        # In a real pipeline, this processed_data would be fed to the model DataLoader
        print(f"Processing Train file {i+1}: {processed_data} (Augmented)")

    # Process test data (without augmentation)
    for i in range(min(3, len(test_files))):
        processed_data = preprocess_and_augment(test_files[i], TARGET_SIZE, augment=False)
        print(f"Processing Test file {i+1}: {processed_data} (No Augmentation)")
        
    # Final step: write split lists to disk (useful for later model training)
    with open(os.path.join(OUTPUT_DIR, 'train_files.txt'), 'w') as f:
        f.write('\n'.join(train_files))
    with open(os.path.join(OUTPUT_DIR, 'test_files.txt'), 'w') as f:
        f.write('\n'.join(test_files))
    
    print(f"\nSuccessfully created file lists in {OUTPUT_DIR}")
