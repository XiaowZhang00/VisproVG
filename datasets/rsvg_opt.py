#!/usr/bin/env python
# -*-coding: utf -8-*-
import os
import re
import xml.etree.ElementTree as ET
import pandas as pd
import numpy as np
import cv2
from PIL import Image
import util
from util.transforms import letterbox
# from torchvision.transforms import Compose, ToTensor, Normalize
import datasets.transforms_image as T
import matplotlib.pyplot as plt
import torch.utils.data as data
import random
import torch
from torchvision import transforms as torch_transforms
from pathlib import Path

from category import collect_vocab, first_vocab_match

def filelist(root, file_type):
    return [os.path.join(directory_path, f) for directory_path, directory_name, files in os.walk(root) for f in files if f.endswith(file_type)]

class RSVGDataset(data.Dataset):
    def __init__(self, images_path, anno_path, imsize=1024, transform= None, augment= False,
                 split='train', testmode=False, args=None):
        self.images = []
        self.images_path = images_path
        self.anno_path = anno_path
        self.imsize = imsize
        self.augment = augment
        self.transform = transform
        self.split = split
        self.testmode = testmode
        self.args = args

        rsvg_root = Path(getattr(args, 'rsvg_path', 'data/OPT_RSVG_processed'))
        split_file = rsvg_root / f'{split}.txt'
        file = open(split_file, "r").readlines()
        Index = [int(index.strip('\n')) for index in file]
        count = 0
        annotations = filelist(anno_path, '.xml')

        # Visual-prompt category: desc_match (default) or first
        vp_source = getattr(args, 'vp_category_source', 'desc_match') if args is not None else 'desc_match'
        self.vp_category_source = vp_source

        vocab_dir = getattr(args, 'vp_category_vocab_ann_dir', None) if args is not None else None
        if vocab_dir is None:
            vocab_dir = str(rsvg_root / "Annotations")
        xml_files = sorted(Path(vocab_dir).glob("*.xml"))
        vocab = collect_vocab(xml_files) if xml_files else []
        self.vocab = vocab
        vocab_raw_sorted = sorted({v.raw for v in vocab}, key=lambda s: (s.lower(), s))
        self.name2id = {n: i for i, n in enumerate(vocab_raw_sorted)}
        self._fallback_cat_name = vocab_raw_sorted[0] if vocab_raw_sorted else None

        for anno_path in annotations:
            root = ET.parse(anno_path).getroot()
            for member in root.findall('object'):
                if count in Index:
                    imageFile = str(images_path) + '/' + root.find("./filename").text
                    box = np.array([int(member[2][0].text), int(member[2][1].text), int(member[2][2].text), int(member[2][3].text)],dtype=np.float32)
                    text = member[3].text
                    if self.vp_category_source == 'first':
                        cat_name = self._fallback_cat_name
                    else:
                        hit = first_vocab_match(text or "", self.vocab or [])
                        cat_name = hit.raw if hit is not None else self._fallback_cat_name
                    cat_id = self.name2id.get(cat_name, -1) if cat_name is not None else -1
                    self.images.append((imageFile, box, text, cat_id, cat_name))
                count += 1

    def pull_item(self, idx):
        img_path, bbox, phrase, cat_id, cat_name = self.images[idx]
        # bbox =torch.tensor(bbox).to(torch.float)
        bbox = np.array(bbox, dtype=int)  # box format: to x1 y1 x2 y2
        # img_bgr = cv2.imread(img_path)
        # img = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        img = Image.open(img_path).convert('RGB')
        # img = np.array(img)

        return img, phrase, bbox, img_path, cat_id, cat_name

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img, phrase, bbox, img_path, cat_id, cat_name  = self.pull_item(idx)
        # phrase = phrase.lower()
        caption = " ".join(phrase.lower().split())

        # seems a bug in torch transformation resize, so separate in advance
        # h, w = img.shape[0], img.shape[1]
        w, h = img.size
        mask = np.zeros_like(img)

        if self.testmode:
            img = np.array(img)
            img, mask, ratio, dw, dh = letterbox(img, mask, self.imsize)
            bbox[0], bbox[2] = bbox[0] * ratio + dw, bbox[2] * ratio + dw
            bbox[1], bbox[3] = bbox[1] * ratio + dh, bbox[3] * ratio + dh
        bbox = torch.tensor([bbox[0], bbox[1], bbox[2], bbox[3]]).to(torch.float)
        bbox = bbox.unsqueeze(0)

        target = {}
        target["dataset_name"] = "RSVG"
        target["boxes"] = bbox
        target["labels"] = torch.tensor([1])
        target["category"] = torch.tensor([int(cat_id)], dtype=torch.long)
        if caption is not None:
            target["caption"] = caption
        # target["image_id"] = image_id
        target["valid"] = torch.tensor([1])
        target["orig_size"] = torch.as_tensor([int(h), int(w)])
        target["size"] = torch.as_tensor([int(h), int(w)])

        # Norm, to tensor
        if self.transform is not None:
            img, target = self.transform(img, target)

        if self.testmode:
            return img.unsqueeze(0), target, dw, dh, img_path, ratio
        else:
            return img.unsqueeze(0), target
        # return img: [1, 3, H, W], the first dimension means T = 1.

class RandomColorJitter(object):
    def __init__(self, brightness=0.4, contrast=0.4, saturation=0.4, hue=0.1):
        self.color_jitter = torch_transforms.ColorJitter(
            brightness=brightness,
            contrast=contrast,
            saturation=saturation,
            hue=hue
        )
    
    def __call__(self, img, target):
        return self.color_jitter(img), target

class FixedResize(object):
    def __init__(self, size, max_size=None):
        self.size = size
        self.max_size = max_size
    
    def __call__(self, img, target=None):
        from datasets.transforms_image import resize
        return resize(img, target, self.size, self.max_size)


class FixedHorizontalFlip(object):
    def __init__(self, flip=True):
        self.flip = flip
    
    def __call__(self, img, target):
        from datasets.transforms_image import hflip
        if self.flip:
            return hflip(img, target)
        return img, target


def make_coco_transforms(image_set, cautious):

    normalize = T.Compose([T.ToTensor(), T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])

    scales = [512, 640, 768, 896, 1024]

    max_size = 1024
    if image_set == "train":
        horizontal = [] if cautious else [T.RandomHorizontalFlip()]
        return T.Compose(
            horizontal
            + [
                T.RandomResize(scales, max_size=max_size),
                RandomColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.05),
                normalize,
            ]
        )

    else:
        return T.Compose([
        T.ToTensor(),
        T.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225])
    ])


    raise ValueError(f"unknown {image_set}")

def make_tta_transforms():
    normalize = T.Compose([T.ToTensor(), T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
    
    tta_scales = [512, 640, 768, 896, 1024]
    
    tta_transforms = []
    
    for scale in tta_scales:
        tta_transforms.append(
            T.Compose([
                FixedResize(scale, max_size=1024),
                normalize,
            ])
        )
    
    return tta_transforms

def build(image_set, args):
    root = Path(args.rsvg_path)
    assert root.exists(), f'provided YTVOS path {root} does not exist'
    input_transform = T.Compose([
        T.ToTensor(),
        T.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225])
    ])

    img_folder = root / "JPEGImages"
    ann_file = root / "Annotations"

    dataset = RSVGDataset(
        img_folder,
        ann_file,
        transform=make_coco_transforms(image_set, False),
        split=image_set,
        testmode=(image_set == 'test'),
        args=args,
    )
    return dataset


