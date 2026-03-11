"""
SSUL
Copyright (c) 2021-present NAVER Corp.
MIT License
"""

import os
import sys
import torch.utils.data as data
import numpy as np
import json

import torch
from PIL import Image

from utils.tasks import get_dataset_list, get_tasks


def voc_cmap(N=256, normalized=False):
    def bitget(byteval, idx):
        return ((byteval & (1 << idx)) != 0)

    dtype = 'float32' if normalized else 'uint8'
    cmap = np.zeros((N, 3), dtype=dtype)
    for i in range(0, N):
        r = g = b = 0
        c = i
        for j in range(8):
            r = r | (bitget(c, 0) << 7 - j)
            g = g | (bitget(c, 1) << 7 - j)
            b = b | (bitget(c, 2) << 7 - j)
            c = c >> 3

        cmap[i] = np.array([r, g, b])

    cmap[254] = np.array([0, 0, 0])  # bg
    cmap[255] = np.array([0, 0, 0])  # bg
    cmap[200] = np.array([192, 192, 192])  # unknown
    cmap = cmap / 255 if normalized else cmap
    return cmap


class VOCSegmentation(data.Dataset):
    cmap = voc_cmap()

    def __init__(self,
                 opts,
                 image_set='train',
                 transform=None,
                 cil_step=0,
                 mem_size=0):

        self.root = opts.data_root
        self.task = opts.task
        self.unknown = opts.unknown

        self.image_set = image_set
        self.transform = transform

        ddpm_root = opts.ddpm_root
        # image_dir = os.path.join(self.root)  # , 'JPEGImages')

        if not os.path.isdir(self.root):
            raise RuntimeError('Dataset not found or corrupted.')

        self.target_cls = get_tasks('dresden', self.task, cil_step)
        self.target_cls += [255]

        if image_set == 'test':
            file_names = get_dataset_list('dresden', self.task, 'test', image_set, self.root)

        elif image_set == 'memory':
            raise NotImplementedError

        else:
            file_names = get_dataset_list('dresden', self.task, cil_step, image_set, self.root)

        self.images = [x[0] for x in file_names]
        self.masks = [(x[0].replace("image", "mask"), x[1]) for x in file_names]
        self.file_names = file_names

        num = max(len(self.images) // len(os.listdir(ddpm_root)), 1)

        if opts.generate and image_set == 'train':
            num_images = len(self.images)
            num_generated = len(os.listdir(ddpm_root))
            if num_images < num_generated:
                self.images += self.images * (num_generated // num_images)
                self.masks += self.masks * (num_generated // num_images)
                self.file_names += self.file_names * (num_generated // num_images)
            generated_image = []
            generated_mask = []
            generated_file_names = []
            for _ in range(num):
                for ddpm_image in os.listdir(ddpm_root):
                    if ddpm_image.endswith(".png"):
                        generated_image.append(os.path.join(ddpm_root, ddpm_image))
                        generated_mask.append((None, 255))
                        generated_file_names.append((os.path.join(ddpm_root, ddpm_image), 255))

            self.images += generated_image
            self.masks += generated_mask
            self.file_names += generated_file_names

        # class re-ordering
        all_steps = get_tasks('dresden', self.task)
        all_classes = []
        for i in range(len(all_steps)):
            all_classes += all_steps[i]
        print("all_classes", all_classes)
        self.ordering_map = np.zeros(256, dtype=np.uint8) + 255
        self.ordering_map[:len(all_classes)] = [all_classes.index(x) for x in range(len(all_classes))]

        print(image_set, len(self.images), len(self.masks))
        assert (len(self.images) == len(self.masks))

    def __getitem__(self, index):
        """
        Args:
            index (int): Index
        Returns:
            tuple: (image, target) where target is the image segmentation.
        """
        file_name = self.file_names[index]

        img = Image.open(self.images[index]).convert('RGB')
        original_width, original_height = img.size
        new_width = original_width // 2
        new_height = original_height // 2
        img = img.resize((new_width, new_height))

        if self.masks[index][0] is not None and "multilabel" not in self.masks[index][0]:
            target = Image.open(self.masks[index][0]).convert('L')
            target = target.resize((new_width, new_height))
            target = np.array(target)
            mask_cls = self.masks[index][1]
            target = np.where(target > 127, mask_cls, 255)
            target = self.gt_label_mapping(target)
        elif self.masks[index][0] is not None and "multilabel" in self.masks[index][0]:
            # target = Image.fromarray(np.zeros(img.size[::-1], dtype=np.uint8))
            target = np.zeros(img.size[::-1], dtype=np.uint8)
            classes = ["abdominal_wall", "colon", "liver", "pancreas", "small_intestine", "spleen", "stomach"]
            for i, cls in enumerate(classes):
                mask_file_name = self.masks[index][0].replace(".png", f"_{cls}.png")
                target_one = Image.open(mask_file_name).convert('L')
                target_one = target_one.resize((new_width, new_height))
                target_one = np.array(target_one)
                target = np.where(np.array(target_one) > 127, i, target)
                # target += target_one
            target = Image.fromarray(target)
        else:
            target = Image.fromarray(np.zeros(img.size[::-1], dtype=np.uint8))

        sal_map = Image.fromarray(np.ones(target.size[::-1], dtype=np.uint8))

        if self.transform is not None:
            img, target, sal_map = self.transform(img, target, sal_map)

        if self.image_set == 'train' and not self.unknown:
            target = torch.where(target == 255, torch.zeros_like(target), target)

        return img, target.long(), sal_map, file_name

    def __len__(self):
        return len(self.images)

    def gt_label_mapping(self, gt):
        gt = np.array(gt, dtype=np.uint8)
        if self.image_set != 'test':
            gt = np.where(np.isin(gt, self.target_cls), gt, 0)
        gt = self.ordering_map[gt]
        gt = Image.fromarray(gt)

        return gt

    @classmethod
    def decode_target(cls, mask):
        """decode semantic mask to RGB image"""
        return cls.cmap[mask]
