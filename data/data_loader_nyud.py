from torch.utils import data
import os
from os.path import join
import numpy as np
import torch
import torchvision.transforms as transforms
from PIL import Image


class NYUD_RCFLoader(data.Dataset):
    """
    Dataloader NYUDv2 train split (RCF-style single annotation).

    Why single-annotation style (= pretrain_voc pipeline, NOT train_test3 multi-granularity):
    each NYUD image has exactly ONE ground truth (RCF convention: "NYUD only has one ground
    truth for each image"). Verified locally: train GT is a 425x560x3 uint8 png with values
    {0, 255} -- binary, no annotator plurality, so there is no coarse/middle/fine granularity
    to build (train_test3's 3-level sort needs multiple annotators).

    List: ImageSets/image-train.txt, 19080 lines = 795 scenes x 24 variants
    (8 rot/flip x 3 scales), two columns:
        train/Images/images/img_6006.png train/GT/GT/img_6006.png
    Both paths are relative to --dataset root.

    Note on scale-0.5 variants (~212x280 < 320): crop_320's guard (same as VOC loader)
    anchors the box at (0,0); PIL crops out-of-bounds regions as black. Image black border
    carries no signal and GT black border counts as background -- same behavior as the
    official VOC loader on small crops.
    """
    def __init__(self, root='E:/DATA/NYUD', split='train', transform=False):
        self.root = root
        self.split = split
        self.transform = transform
        if self.split == 'train':
            self.filelist = join(root, 'ImageSets', 'image-train.txt')
        elif self.split == 'test':
            self.filelist = join(root, 'ImageSets', 'image-test.txt')
        else:
            raise ValueError("Invalid split type!")
        with open(self.filelist, 'r') as f:
            self.filelist = f.readlines()

    def __len__(self):
        return len(self.filelist)

    def crop_320(self, img, gt_list):
        # verbatim from data_loader_pretrain_voc.py (guard included)
        w, h = img.size
        if w - 320 <= 0:
            random_w = 0
        else:
            random_w = np.random.randint(0, w - 320)
        if h - 320 <= 0:
            random_h = 0
        else:
            random_h = np.random.randint(0, h - 320)

        box = (random_w, random_h, random_w + 320, random_h + 320)
        img = img.crop(box)
        for index in range(len(gt_list)):
            gt_list[index] = gt_list[index].crop(box)
            gt_list[index] = torch.from_numpy(np.array(gt_list[index]))
            gt_list[index] = gt_list[index].unsqueeze(0)
            gt_list[index] = gt_list[index].float()

        img = transforms.ToTensor()(img)
        img = img.float()

        return img, gt_list

    def __getitem__(self, index):
        if self.split == "train":
            img_lb_file = self.filelist[index].strip("\n").split(" ")
            img_file = img_lb_file[0]
            lb_file = img_lb_file[-1]

            img = Image.open(join(self.root, img_file)).convert('RGB')

            lb = np.array(Image.open(join(self.root, lb_file)), dtype=np.float32)
            lb = lb.astype(np.uint8)
            if lb.ndim == 3:
                lb = np.squeeze(lb[:, :, 0])
            assert lb.ndim == 2
            lb_list = [Image.fromarray(lb)]
            img, lb_list = self.crop_320(img, lb_list)
            lb = lb_list[0]
            lb = lb / 255
            lb[lb > 0] = 1  # Binarize the label
            lb = lb.float()

            return img, lb
        else:
            # test split: full image, ToTensor /255 (same as demo-nyud / official NYUD_Loader)
            img_file = self.filelist[index].strip("\n").split(" ")[0]
            img = Image.open(join(self.root, img_file)).convert('RGB')
            img = transforms.ToTensor()(img)
            return img
