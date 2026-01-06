#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Convert RSVG dataset from CSV format to XML format matching OPT_RSVG_processed structure
"""
import os
import re
import xml.etree.ElementTree as ET
from xml.dom import minidom
from PIL import Image
from collections import defaultdict
import shutil

def prettify(elem):
    """Return a pretty-printed XML string for the Element."""
    rough_string = ET.tostring(elem, 'unicode')
    reparsed = minidom.parseString(rough_string)
    return reparsed.toprettyxml(indent="  ")

def extract_category_from_filename(image_name):
    """Extract category name from image filename.
    Format: number_number_number_number_category.jpg
    Extract the part after the 4th underscore and before the dot, replace underscores with spaces.
    Example: 279083_4582370_512_32617_sport_swimming.jpg -> 'sport swimming'
    """
    # Remove extension
    name_without_ext = os.path.splitext(image_name)[0]
    
    # Split by underscore
    parts = name_without_ext.split('_')
    
    # Get the part after the 4th underscore (index 4 and onwards)
    if len(parts) > 4:
        category_parts = parts[4:]
        category = ' '.join(category_parts)
        return category
    else:
        # Fallback: try to extract from phrase if filename format is different
        return "object"

def get_image_size(image_path):
    """Get image dimensions"""
    try:
        with Image.open(image_path) as img:
            return img.size[0], img.size[1]
    except Exception as e:
        print(f"Warning: Could not get size for {image_path}: {e}")
        return 800, 800  # Default size

def parse_annotation_line(line):
    """Parse a line from rsvg_hr_*.txt file"""
    parts = line.strip().split(',')
    if len(parts) < 6:
        return None
    
    image_name = parts[0]
    x1 = float(parts[1])
    y1 = float(parts[2])
    x2 = float(parts[3])
    y2 = float(parts[4])
    phrase = ','.join(parts[5:])  # Phrase may contain commas
    
    return {
        'image_name': image_name,
        'bbox': [x1, y1, x2, y2],
        'phrase': phrase
    }

def create_xml_annotation(annotation_data, image_path, output_path, index):
    """Create XML annotation file"""
    # Get image dimensions
    width, height = get_image_size(image_path)
    
    # Extract category from image filename
    category = extract_category_from_filename(annotation_data['image_name'])
    
    # Create XML structure
    annotation = ET.Element('annotation')
    
    # Filename (use index-based name to match target format)
    filename_elem = ET.SubElement(annotation, 'filename')
    filename_elem.text = f"{index:05d}.jpg"
    
    # Source
    source_elem = ET.SubElement(annotation, 'source')
    database_elem = ET.SubElement(source_elem, 'database')
    database_elem.text = 'RSVG'
    
    # Size
    size_elem = ET.SubElement(annotation, 'size')
    width_elem = ET.SubElement(size_elem, 'width')
    width_elem.text = str(width)
    height_elem = ET.SubElement(size_elem, 'height')
    height_elem.text = str(height)
    depth_elem = ET.SubElement(size_elem, 'depth')
    depth_elem.text = '3'
    
    # Object
    object_elem = ET.SubElement(annotation, 'object')
    name_elem = ET.SubElement(object_elem, 'name')
    name_elem.text = category
    pose_elem = ET.SubElement(object_elem, 'pose')
    pose_elem.text = 'Unspecified'
    
    # Bounding box
    bndbox_elem = ET.SubElement(object_elem, 'bndbox')
    xmin_elem = ET.SubElement(bndbox_elem, 'xmin')
    xmin_elem.text = str(int(annotation_data['bbox'][0]))
    ymin_elem = ET.SubElement(bndbox_elem, 'ymin')
    ymin_elem.text = str(int(annotation_data['bbox'][1]))
    xmax_elem = ET.SubElement(bndbox_elem, 'xmax')
    xmax_elem.text = str(int(annotation_data['bbox'][2]))
    ymax_elem = ET.SubElement(bndbox_elem, 'ymax')
    ymax_elem.text = str(int(annotation_data['bbox'][3]))
    
    # Description
    description_elem = ET.SubElement(object_elem, 'description')
    description_elem.text = annotation_data['phrase']
    
    # Write XML file
    xml_string = prettify(annotation)
    # Remove the XML declaration line added by prettify and add our own
    lines = xml_string.split('\n')
    if lines[0].startswith('<?xml'):
        xml_string = '\n'.join(lines[1:])
    
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write('<?xml version="1.0" ?>\n')
        f.write(xml_string)
    
    return category

def process_split(source_file, images_dir, output_dir, split_name):
    """Process a split (train/test) and create XML files and index file"""
    print(f"Processing {split_name} split...")
    
    # Create output directories
    annotations_dir = os.path.join(output_dir, 'Annotations')
    os.makedirs(annotations_dir, exist_ok=True)
    
    # Read annotations
    annotations = []
    with open(source_file, 'r', encoding='utf-8') as f:
        for line in f:
            anno = parse_annotation_line(line)
            if anno:
                annotations.append(anno)
    
    print(f"Found {len(annotations)} annotations in {split_name}")
    
    # Process each annotation
    indices = []
    image_counter = {}  # Track how many annotations per image
    
    for idx, anno in enumerate(annotations):
        image_name = anno['image_name']
        image_path = os.path.join(images_dir, image_name)
        
        if not os.path.exists(image_path):
            print(f"Warning: Image not found: {image_path}")
            continue
        
        # Create XML file
        xml_path = os.path.join(annotations_dir, f"{idx:05d}.xml")
        category = create_xml_annotation(anno, image_path, xml_path, idx)
        
        indices.append(str(idx))
        
        # Copy image with new name (if not already copied)
        new_image_name = f"{idx:05d}.jpg"
        new_image_path = os.path.join(output_dir, 'JPEGImages', new_image_name)
        os.makedirs(os.path.join(output_dir, 'JPEGImages'), exist_ok=True)
        
        if not os.path.exists(new_image_path):
            shutil.copy2(image_path, new_image_path)
    
    # Write index file
    index_file = os.path.join(output_dir, f'{split_name}.txt')
    with open(index_file, 'w', encoding='utf-8') as f:
        f.write('\n'.join(indices))
    
    print(f"Created {len(indices)} XML files and index file for {split_name}")
    return len(indices)

def process_split_with_offset(source_file, images_dir, output_dir, split_name, offset):
    """Process a split with an index offset"""
    print(f"Processing {split_name} split with offset {offset}...")
    
    # Create output directories
    annotations_dir = os.path.join(output_dir, 'Annotations')
    os.makedirs(annotations_dir, exist_ok=True)
    
    # Read annotations
    annotations = []
    with open(source_file, 'r', encoding='utf-8') as f:
        for line in f:
            anno = parse_annotation_line(line)
            if anno:
                annotations.append(anno)
    
    print(f"Found {len(annotations)} annotations in {split_name}")
    
    # Process each annotation
    indices = []
    
    for local_idx, anno in enumerate(annotations):
        global_idx = offset + local_idx
        image_name = anno['image_name']
        image_path = os.path.join(images_dir, image_name)
        
        if not os.path.exists(image_path):
            print(f"Warning: Image not found: {image_path}")
            continue
        
        # Create XML file
        xml_path = os.path.join(annotations_dir, f"{global_idx:05d}.xml")
        category = create_xml_annotation(anno, image_path, xml_path, global_idx)
        
        indices.append(str(global_idx))
        
        # Copy image with new name
        new_image_name = f"{global_idx:05d}.jpg"
        new_image_path = os.path.join(output_dir, 'JPEGImages', new_image_name)
        os.makedirs(os.path.join(output_dir, 'JPEGImages'), exist_ok=True)
        
        if not os.path.exists(new_image_path):
            shutil.copy2(image_path, new_image_path)
    
    # Write index file
    index_file = os.path.join(output_dir, f'{split_name}.txt')
    with open(index_file, 'w', encoding='utf-8') as f:
        f.write('\n'.join(indices))
    
    print(f"Created {len(indices)} XML files and index file for {split_name}")
    return len(indices)

def main():
    source_dir = 'data/rsvg'
    target_dir = 'data/rsvg_processed'
    images_dir = os.path.join(source_dir, 'images')
    
    # Create output directory
    os.makedirs(target_dir, exist_ok=True)
    os.makedirs(os.path.join(target_dir, 'Annotations'), exist_ok=True)
    os.makedirs(os.path.join(target_dir, 'JPEGImages'), exist_ok=True)
    
    # Process train split
    train_file = os.path.join(source_dir, 'Annotations', 'rsvg_hr_train.txt')
    train_count = 0
    if os.path.exists(train_file):
        train_count = process_split(train_file, images_dir, target_dir, 'train')
        print(f"Train: {train_count} samples")
    
    # Process test split
    test_file = os.path.join(source_dir, 'Annotations', 'rsvg_hr_test.txt')
    if os.path.exists(test_file):
        # Process test with offset
        test_count = process_split_with_offset(test_file, images_dir, target_dir, 'test', train_count)
        print(f"Test: {test_count} samples")
    
    # Create val split (empty or split from test if needed)
    # For now, create an empty val.txt
    val_file = os.path.join(target_dir, 'val.txt')
    with open(val_file, 'w') as f:
        f.write('')
    print("Created empty val.txt (you may need to split data manually)")
    
    print(f"\nConversion complete! Output saved to {target_dir}")

if __name__ == '__main__':
    main()

