import os
import shutil
from sklearn.model_selection import train_test_split

def split_data_per_class(source_dir, base_dir, train_ratio=0.7, val_ratio=0.15, test_ratio=0.15):
    """
    Splits dataset into train, val, and test folders preserving class subfolders.

    Args:
        source_dir (str): Path to folder containing class subfolders with images.
        base_dir (str): Path where train/val/test folders will be created.
        train_ratio (float): Proportion of training data.
        val_ratio (float): Proportion of validation data.
        test_ratio (float): Proportion of test data.
    """
    classes = [d for d in os.listdir(source_dir) if os.path.isdir(os.path.join(source_dir, d))]
    for cls in classes:
        class_dir = os.path.join(source_dir, cls)
        images = [f for f in os.listdir(class_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]

        if not images:
            print(f"No images found in class folder: {cls}")
            continue

        # Split into train+val and test
        train_and_val, test = train_test_split(images, test_size=test_ratio, random_state=42)
        # Adjust val ratio relative to train+val
        val_ratio_adjusted = val_ratio / (train_ratio + val_ratio)
        train, val = train_test_split(train_and_val, test_size=val_ratio_adjusted, random_state=42)

        for split_name, split_list in zip(['train', 'val', 'test'], [train, val, test]):
            split_class_dir = os.path.join(base_dir, split_name, cls)
            os.makedirs(split_class_dir, exist_ok=True)
            for img in split_list:
                src_path = os.path.join(class_dir, img)
                dst_path = os.path.join(split_class_dir, img)
                if os.path.abspath(src_path) != os.path.abspath(dst_path):
                    shutil.copy(src_path, dst_path)

    print("Data successfully split into train/val/test folders per class.")

def main():
    source_dir = "face_dataset/all_images"  # This folder should contain subfolders for each class
    base_dir = "face_dataset"                # train/, val/, test/ folders will be created here
    split_data_per_class(source_dir, base_dir)

if __name__ == "__main__":
    main()
