import os
import xml.etree.ElementTree as ET
from PIL import Image
import random
import shutil

# Paths
images_path = "original_dataset/images"
annotations_path = "original_dataset/annotations"

output_images_train = "dataset/images/train"
output_images_val = "dataset/images/val"
output_labels_train = "dataset/labels/train"
output_labels_val = "dataset/labels/val"

# Create folders automatically
os.makedirs(output_images_train, exist_ok=True)
os.makedirs(output_images_val, exist_ok=True)
os.makedirs(output_labels_train, exist_ok=True)
os.makedirs(output_labels_val, exist_ok=True)

# Class mapping (CHECK spelling matches your XML exactly)
class_dict = {
    "with_mask": 0,
    "without_mask": 1,
    "mask_weared_incorrect": 2
}

# Get all XML files
xml_files = [f for f in os.listdir(annotations_path) if f.endswith(".xml")]

# Shuffle and split 80% train / 20% val
random.shuffle(xml_files)
split_index = int(0.8 * len(xml_files))
train_files = xml_files[:split_index]
val_files = xml_files[split_index:]

def convert(files, img_output, label_output):
    for xml_file in files:
        tree = ET.parse(os.path.join(annotations_path, xml_file))
        root = tree.getroot()

        image_file = root.find("filename").text
        image_path = os.path.join(images_path, image_file)

        # Open image to get width & height
        img = Image.open(image_path)
        width, height = img.size

        # Copy image to YOLO folder
        shutil.copy(image_path, os.path.join(img_output, image_file))

        # Create label file
        label_path = os.path.join(label_output, xml_file.replace(".xml", ".txt"))
        with open(label_path, "w") as f:
            for obj in root.findall("object"):
                class_name = obj.find("name").text.strip()

                if class_name not in class_dict:
                    continue

                class_id = class_dict[class_name]

                bbox = obj.find("bndbox")
                xmin = float(bbox.find("xmin").text)
                ymin = float(bbox.find("ymin").text)
                xmax = float(bbox.find("xmax").text)
                ymax = float(bbox.find("ymax").text)

                # Convert to YOLO format (normalized)
                x_center = ((xmin + xmax) / 2) / width
                y_center = ((ymin + ymax) / 2) / height
                box_width = (xmax - xmin) / width
                box_height = (ymax - ymin) / height

                f.write(f"{class_id} {x_center} {y_center} {box_width} {box_height}\n")

# Run conversion
convert(train_files, output_images_train, output_labels_train)
convert(val_files, output_images_val, output_labels_val)

print("✅ Dataset converted successfully!")