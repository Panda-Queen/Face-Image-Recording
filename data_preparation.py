import os
import shutil
from sklearn.model_selection import train_test_split


def split_data(source_dir, base_dir, train_ratio=0.7, val_ratio=0.15, test_ratio=0.15):
    # Get list of image files
    images = [f for f in os.listdir(source_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]

    # Check if there are images to split
    if not images:
        print(f"No images found in {source_dir}. Please check the folder.")
        return

    # Split data into train+val and test
    train_and_val, test = train_test_split(images, test_size=test_ratio, random_state=42)

    # Split train+val into train and val
    val_ratio_adjusted = val_ratio / (train_ratio + val_ratio)
    train, val = train_test_split(train_and_val, test_size=val_ratio_adjusted, random_state=42)

    # Create target directories if they don't exist and copy files
    for split_name, split_list in zip(['train', 'val', 'test'], [train, val, test]):
        split_dir = os.path.join(base_dir, split_name)
        os.makedirs(split_dir, exist_ok=True)
        for img in split_list:
            src_path = os.path.join(source_dir, img)
            dst_path = os.path.join(split_dir, img)
            # Avoid copying if source and destination are the same file
            if os.path.abspath(src_path) != os.path.abspath(dst_path):
                shutil.copy(src_path, dst_path)

    print(f"Data successfully split into train ({len(train)}), val ({len(val)}), and test ({len(test)}) folders.")


def main():
    source_dir = "face_dataset/all_images"  # Make sure this folder contains all raw images
    base_dir = "face_dataset"
    split_data(source_dir, base_dir)


if __name__ == "__main__":
    main()
