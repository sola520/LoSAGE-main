"""
The code for pre-training SAUGE on PASCAL VOC (BSDS_PASCAL).
Single-GPU. Adapted to sauge_vitl (EGA) + LoRA, aligned with train_test3.
The framework of training code is based on https://github.com/ZhouCX117/UAED_MuGE.
"""
import torch
from torch import nn
train_root = "./"
import os, sys
sys.path.append(train_root)

import numpy as np
from PIL import Image
import argparse
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import matplotlib
matplotlib.use('Agg')

from data.data_loader_pretrain_voc import VOC_RCFLoader

MODEL_NAME = "model.losage_vit"
import importlib
Model = importlib.import_module(MODEL_NAME)

from torch.utils.data import DataLoader
import torch.backends.cudnn as cudnn
from utils import Logger, Averagvalue, save_checkpoint
from os.path import join, split, isdir, splitext, split, abspath, dirname
import scipy.io as io
from shutil import copyfile
import random
import ssl
ssl._create_default_https_context = ssl._create_unverified_context
from segment_anything import sam_model_registry, SamAutomaticMaskGenerator
from segment_anything.modeling.lora_adapter import (
    apply_lora_to_sam, count_params, enable_encoder_grad, enable_encoder_checkpointing,
)

parser = argparse.ArgumentParser(description='PyTorch Training (VOC pretrain, single-GPU)')
parser.add_argument('--batch_size', default=3, type=int, metavar='BT', help='batch size')
parser.add_argument('--LR', '--learning_rate', default=0.0001, type=float,
                    metavar='LR', help='initial learning rate')
parser.add_argument('--weight_decay', '--wd', default=0.0005, type=float,
                    metavar='W', help='default weight decay')
parser.add_argument('--stepsize', default=6, type=int,
                    metavar='SS', help='learning rate step size')
parser.add_argument('--maxepoch', default=20, type=int, metavar='N',
                    help='number of total epochs to run')
parser.add_argument('--start_epoch', default=0, type=int, metavar='N',
                    help='manual epoch number (useful on restarts)')
parser.add_argument('--print_freq', '-p', default=200, type=int,
                    metavar='N', help='print frequency (default: 50)')
parser.add_argument('--gpus', default='0', type=str, help='GPU ID')
parser.add_argument('--tmp', help='tmp folder', default='logs/voc_pretrain/vitl/')
parser.add_argument('--dataset', help='root folder of VOC dataset', default='./data_file/PASCAL')
parser.add_argument('--itersize', default=1, type=int, metavar='IS', help='iter size')
parser.add_argument('--sam_type', default="vit_l", type=str, help='type of sam model')
parser.add_argument('--sam_ckpt', default="./segment_anything/ckpt/sam_vit_l_0b3195.pth", type=str,
                    help='ckpt path of sam model')
parser.add_argument('--num_workers', default=4, type=int)
parser.add_argument('--pin_memory', action='store_true')
parser.add_argument('--use_dgc', default=1, type=int, choices=[0, 1])
parser.add_argument('--use_cgm', default=1, type=int, choices=[0, 1])

# ---- D1: LoRA adapters on the (frozen) SAM image encoder ----
# lora_enable=0 (default) => identical to the no-LoRA baseline; =1 => inject LoRA
parser.add_argument('--lora_enable', default=1, type=int, choices=[0, 1],
                    help='0 = no LoRA (baseline); 1 = inject LoRA into the image encoder')
parser.add_argument('--lora_r', default=4, type=int, help='LoRA rank')
parser.add_argument('--lora_alpha', default=8, type=int, help='LoRA alpha (effective scale = alpha/r)')
parser.add_argument('--lora_blocks', default="all", type=str,
                    help='which ViT blocks: "all" | "global" | comma list e.g. "0,1,30,31"')
parser.add_argument('--lora_modules', default="qkv,proj", type=str,
                    help='which linears: comma list from {qkv,proj,mlp_fc1,mlp_fc2}')
parser.add_argument('--lora_dropout', default=0.0, type=float)
parser.add_argument('--lora_checkpoint', default=1, type=int, choices=[0, 1],
                    help='1 = checkpoint encoder blocks (less VRAM, ~25% slower); 0 = off')
args = parser.parse_args()

os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["CUDA_VISIBLE_DEVICES"] = args.gpus
THIS_DIR = abspath(dirname(__file__))
TMP_DIR = join(THIS_DIR, args.tmp + "{}".format(MODEL_NAME[6:]))

if not isdir(TMP_DIR):
    os.makedirs(TMP_DIR)

file_name = os.path.basename(__file__)
copyfile(join(train_root, MODEL_NAME[:5], MODEL_NAME[6:] + ".py"), join(TMP_DIR, MODEL_NAME[6:] + ".py"))
copyfile(join(train_root, file_name), join(TMP_DIR, file_name))


def init_seeds(seed=0, cuda_deterministic=False):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if cuda_deterministic:
        cudnn.deterministic = True
        cudnn.benchmark = False
    else:
        cudnn.deterministic = False
        cudnn.benchmark = True


if torch.cuda.is_available():
    if hasattr(torch.backends.cuda, "enable_flash_sdp"):
        torch.backends.cuda.enable_flash_sdp(False)
    if hasattr(torch.backends.cuda, "enable_mem_efficient_sdp"):
        torch.backends.cuda.enable_mem_efficient_sdp(False)
    if hasattr(torch.backends.cuda, "enable_math_sdp"):
        torch.backends.cuda.enable_math_sdp(True)
torch.set_num_threads(1)


def cross_entropy_loss_RCF(prediction, labelef, label_prob=None):
    label = labelef.long()
    mask = label.float()
    num_positive = torch.sum((mask == 1).float()).float()
    num_negative = torch.sum((mask == 0).float()).float()
    num_two = torch.sum((mask == 2).float()).float()
    num_total = label.shape[0] * label.shape[1] * label.shape[2] * label.shape[3]
    assert num_negative + num_positive + num_two == num_total
    assert num_two == 0
    denom = num_positive + num_negative
    denom = torch.clamp(denom, min=1e-6)
    mask[mask == 1] = 1.0 * num_negative / denom
    mask[mask == 0] = 1.1 * num_positive / denom
    mask[mask == 2] = 0
    if label_prob is not None:
        new_mask = mask * torch.exp(label_prob)
    else:
        new_mask = mask
    cost = F.binary_cross_entropy(prediction, labelef, weight=new_mask.detach(), reduction='sum')
    return cost


def step_lr_scheduler(optimizer, epoch, init_lr=args.LR, lr_decay_epoch=args.stepsize):
    lr = init_lr * (0.1 ** (epoch // lr_decay_epoch))
    if epoch % lr_decay_epoch == 0:
        print('LR is set to {}'.format(lr))
    for param_group in optimizer.param_groups:
        param_group['lr'] = lr
    return optimizer


def main():
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    torch.cuda.set_device(0)

    sam = sam_model_registry[args.sam_type](checkpoint=args.sam_ckpt)
    for name, parameter in sam.named_parameters():
        parameter.requires_grad = False

    # ---- D1: inject LoRA into the frozen image encoder (after freeze, before .to) ----
    if args.lora_enable:
        lora_stats = apply_lora_to_sam(
            sam, r=args.lora_r, alpha=args.lora_alpha,
            blocks=args.lora_blocks, modules=args.lora_modules, dropout=args.lora_dropout)
        print('[D1 LoRA] injected:', lora_stats)
        ps = count_params(sam)
        print('[D1 LoRA] SAM params total=%.2fM trainable=%.3fM (%.4f%%)' % (
            ps['total'] / 1e6, ps['trainable'] / 1e6, 100.0 * ps['trainable'] / max(ps['total'], 1)))
        if args.lora_checkpoint:
            ck_stats = enable_encoder_checkpointing(sam)
            print('[D1 LoRA] encoder gradient-checkpointing:', ck_stats)

    sam.to(device=device)
    mask_generator = SamAutomaticMaskGenerator(sam)
    args.cuda = True

    train_dataset = VOC_RCFLoader(root=args.dataset, split="train")
    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size,
        num_workers=args.num_workers, pin_memory=args.pin_memory, drop_last=True, shuffle=True)

    model = Model.SAUGE(
        args,
        sam_generator=mask_generator,
        use_cgm=bool(args.use_cgm),
        use_dgc=bool(args.use_dgc),
    ).to(device)

    # ---- D1: tell the predictor to run the image encoder under grad so LoRA updates ----
    if args.lora_enable:
        enable_encoder_grad(model.sam_generator.model.predictor)
        print('[D1 LoRA] encoder_grad enabled (image encoder now builds autograd graph).')

    log = Logger(join(TMP_DIR, 'init LR:%s-log.txt' % (args.LR)))
    sys.stdout = log

    # LoRA params live on the SAM image encoder, not under model.parameters(), so collect
    # them from `sam` explicitly when LoRA is enabled.
    trainable = [p for p in model.parameters() if p.requires_grad]
    if args.lora_enable:
        trainable += [p for p in sam.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(trainable, lr=args.LR, weight_decay=args.weight_decay)

    tp = count_params(model)
    print('[trainable] total=%.3fM  trainable=%.3fM' % (tp['total'] / 1e6, tp['trainable'] / 1e6))

    for epoch in range(args.start_epoch, args.maxepoch):
        model.train()
        train(train_loader, model, optimizer, epoch,
              save_dir=join(TMP_DIR, 'epoch-%d-training-record' % epoch), log=log)


def train(train_loader, model, optimizer, epoch, save_dir, log):
    optimizer = step_lr_scheduler(optimizer, epoch)

    batch_time = Averagvalue()
    data_time = Averagvalue()
    losses = Averagvalue()

    print(epoch, optimizer.state_dict()['param_groups'][0]['lr'])
    end = time.time()
    epoch_loss = []
    counter = 0

    for i, (image, label) in enumerate(train_loader):
        data_time.update(time.time() - end)
        image, label = image.cuda(), label.cuda()
        outputs, final_output, mask_edge, mask_edge_count = model(image)
        counter += 1

        if mask_edge is None or mask_edge_count is None:
            raise RuntimeError(
                "mask_edge/mask_edge_count is None. Ensure model is in train mode and provides SAM mask features.")

        # VOC pretrain: single binary GT, no uncertainty label_prob (label_prob_cos=None).
        label_prob_cos = None
        loss = None
        final_loss = cross_entropy_loss_RCF(final_output, label, label_prob_cos)
        if isinstance(outputs, (list, tuple)) and len(outputs) > 0:
            for index in range(len(outputs)):
                side_weight = None
                if loss is not None:
                    loss += cross_entropy_loss_RCF(outputs[index], label, side_weight)
                else:
                    loss = cross_entropy_loss_RCF(outputs[index], label, side_weight)
        if loss is None:
            loss = torch.tensor(0.0, device=image.device)

        loss = 0.5 * loss
        loss += final_loss

        loss.backward()

        # capture LoRA grad norm BEFORE optimizer.zero_grad() clears it.
        lora_grad_sum = -1.0  # -1 = not a print-iter this step
        if args.lora_enable and i % args.print_freq == 1:
            lora_grad_sum = 0.0
            _sam_obj = model.sam_generator.model.predictor.model
            for _nm, _p in _sam_obj.named_parameters():
                if 'lora_' in _nm and _p.requires_grad and _p.grad is not None:
                    lora_grad_sum += float(_p.grad.abs().sum())
        if counter == args.itersize:
            optimizer.step()
            optimizer.zero_grad()
            counter = 0

        losses.update(loss.item(), image.size(0))
        epoch_loss.append(loss.item())
        batch_time.update(time.time() - end)
        end = time.time()

        if not isdir(save_dir):
            os.makedirs(save_dir)
        if i % args.print_freq == 1:
            info = (f'Epoch: [{epoch}/{args.maxepoch}][{i}/{len(train_loader)}] '
                    f'Time {batch_time.val:.3f} (avg:{batch_time.avg:.3f}) '
                    f'Loss {losses.val:f} (avg:{losses.avg:f})')
            print(info)
            print(loss.item(), final_loss.item())

            if args.lora_enable:
                print('[D1 LoRA grad-check] |grad|_sum=%.4f (snapshot before zero_grad; >0 => LoRA trains)' % lora_grad_sum)

            for index in range(len(outputs)):
                torchvision.utils.save_image(1 - outputs[index], join(save_dir, "iter-%d-rank-%d.jpg" % (i, index + 1)))
            torchvision.utils.save_image(image, join(save_dir, "iter-%d-img.jpg" % (i)))
            torchvision.utils.save_image(1 - mask_edge, join(save_dir, "iter-%d-mask_edge.jpg" % (i)))
            torchvision.utils.save_image(1 - final_output, join(save_dir, "iter-%d-final.jpg" % (i)))
            torchvision.utils.save_image(1 - label, join(save_dir, "iter-%d-label_final.jpg" % (i)))
            log.flush()

    # LoRA params live on the SAM image encoder, not under model.parameters()
    # (SamAutomaticMaskGenerator is not an nn.Module), so model.state_dict() above omits
    # them -- pull them from the SAM object explicitly so the trained adapters persist.
    extra = {}
    if getattr(args, 'lora_enable', 0):
        _sam = model.sam_generator.model.predictor.model
        extra['lora_state_dict'] = {k: v for k, v in _sam.state_dict().items() if 'lora_' in k}
    save_checkpoint({
        'epoch': epoch,
        'state_dict': model.state_dict(),
        **extra,
    }, filename=join(save_dir, "epoch-%d-checkpoint.pth" % epoch))


if __name__ == '__main__':
    random_seed = 6666
    init_seeds(random_seed)
    main()
