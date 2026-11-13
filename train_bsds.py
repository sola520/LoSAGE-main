"""
The code for training SAUGE (vitl).
Based on train.py, single-GPU only.
"""

import torch
from torch import nn

import os, sys
train_root = "./"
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

from data.data_loader_granularity import BSDS_Loader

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
import cv2
ssl._create_default_https_context = ssl._create_unverified_context
from segment_anything import sam_model_registry, SamAutomaticMaskGenerator
from segment_anything.modeling.lora_adapter import (
    apply_lora_to_sam, count_params, enable_encoder_grad, enable_encoder_checkpointing,
)

parser = argparse.ArgumentParser(description='PyTorch Training')
parser.add_argument('--batch_size', default=3, type=int, metavar='BT',
                    help='batch size')
parser.add_argument('--LR', '--learning_rate', default=0.0001, type=float,
                    metavar='LR', help='initial learning rate')
parser.add_argument('--weight_decay', '--wd', default=0.0005, type=float,
                    metavar='W', help='default weight decay')
parser.add_argument('--stepsize', default=3, type=int,
                    metavar='SS', help='learning rate step size')
parser.add_argument('--maxepoch', default=6, type=int, metavar='N',
                    help='number of total epochs to run')
parser.add_argument('--start_epoch', default=0, type=int, metavar='N',
                    help='manual epoch number (useful on restarts)')
parser.add_argument('--print_freq', '-p', default=200, type=int,
                    metavar='N', help='print frequency (default: 50)')
parser.add_argument('--gpus', default='0', type=str,
                    help='GPU ID')
parser.add_argument('--tmp', help='tmp folder', default='./logs/vitl/tmp1/')
parser.add_argument('--use_pretrain', default=False, type=bool)
parser.add_argument('--pretrain_ckpt', default='./ckpt/bsds/VOC/epoch-19-checkpoint.pth', type=str)
parser.add_argument('--dataset', help='root folder of dataset',
                    default='/home/server1/workspace/GouHekai/Data/BSDS-UAED')
parser.add_argument('--itersize', default=1, type=int,
                    metavar='IS', help='iter size')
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
# gradient-checkpoint the SAM image encoder so LoRA fits on a 24GB GPU (default on w/ LoRA)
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


def step_lr_scheduler(optimizer, epoch, init_lr=args.LR, lr_decay_epoch=3):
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

    train_dataset = BSDS_Loader(root=args.dataset, split="train", thresold=0.2)
    test_dataset = BSDS_Loader(root=args.dataset, split="test", thresold=0.2)
    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size,
        num_workers=args.num_workers, pin_memory=args.pin_memory, drop_last=True, shuffle=True)
    test_loader = DataLoader(
        test_dataset, batch_size=1,
        num_workers=args.num_workers, pin_memory=args.pin_memory, drop_last=True, shuffle=False)
    with open(args.dataset + '/test.lst', 'r') as f:
        test_list = f.readlines()
    test_list = [split(i.rstrip())[1] for i in test_list]
    assert len(test_list) == len(test_loader), "%d vs %d" % (len(test_list), len(test_loader))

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

    if args.use_pretrain:
        ckpt = torch.load(args.pretrain_ckpt, weights_only=True)
        checkpoint = ckpt['state_dict']
        weights_dict = {}
        for k, v in checkpoint.items():
            new_k = k.replace('module.', '') if 'module' in k else k
            new_k = new_k.replace('decoder.', 'STN.')
            new_k = new_k.replace('STN.edgeflow_post_fuse.', 'STN.dgc_post_fuse.')
            new_k = new_k.replace('STN.edgeflow_mask.', 'STN.dgc_mask.')
            new_k = new_k.replace('STN.scfm.', 'STN.cgm.')
            weights_dict[new_k] = v
        # strict=False when LoRA is on: pretrain ckpt has STN weights but no lora_* keys
        missing, unexpected = model.load_state_dict(weights_dict, strict=not args.lora_enable)
        if args.lora_enable:
            real_missing = [k for k in missing if 'lora_' not in k]
            if real_missing:
                print('WARNING: non-LoRA keys missing when loading pretrain:', real_missing[:10])
        # load LoRA weights from the pretrain checkpoint (mirrors demo.py; without this the
        # LoRA adapters stay zero-init and the pretrained encoder adaptation is lost).
        # LoRA structure (incl. the .block. segment from enable_encoder_checkpointing above)
        # is already built, so the saved lora_state_dict keys should match exactly.
        if args.lora_enable and ('lora_state_dict' in ckpt) and ckpt['lora_state_dict']:
            _sam = model.sam_generator.model.predictor.model
            _missing, _unexpected = _sam.load_state_dict(ckpt['lora_state_dict'], strict=False)
            print(f"[LoRA] loaded {len(ckpt['lora_state_dict'])} lora tensors "
                  f"(missing={len(_missing)}, unexpected={len(_unexpected)})")
            if len(_unexpected) > 0:
                print(f"[LoRA] WARNING: {len(_unexpected)} lora keys did NOT match the model "
                      f"(expected 0). Structure mismatch -- train_test3's --lora_checkpoint "
                      f"must match the pretrain run. LoRA is effectively zero-init right now. "
                      f"e.g. unexpected: {_unexpected[:3]}")
        elif args.lora_enable:
            print("[LoRA] WARNING: --use_pretrain with --lora_enable but checkpoint has no "
                  "'lora_state_dict'; LoRA stays zero-init. Ensure the pretrain ckpt was "
                  "LoRA-trained (pretrain_voc.py saves lora_state_dict when --lora_enable=1).")
        # verify LoRA weights actually loaded: lora_B is zero-init in apply_lora_to_sam, so
        # after loading a pretrained ckpt it must be non-zero; ~0 means LoRA stayed zero-init.
        _sam_v = model.sam_generator.model.predictor.model
        _b_sum = sum(float(_p.abs().sum()) for _n, _p in _sam_v.named_parameters() if 'lora_B' in _n)
        _a_sum = sum(float(_p.abs().sum()) for _n, _p in _sam_v.named_parameters() if 'lora_A' in _n)
        print(f"[LoRA verify] lora_B |sum|={_b_sum:.4f}  lora_A |sum|={_a_sum:.4f}")
        print("  => lora_B>>0 = pretrain LoRA 真加载; ~0 = 零初始化没加载")
        print('Load the pretrain model from {} sucessfully.'.format(args.pretrain_ckpt))

    log = Logger(join(TMP_DIR, 'init LR:%s-log.txt' % (args.LR)))
    sys.stdout = log

    # LoRA params live on the SAM image encoder, which is NOT reachable via
    # model.parameters() (SamAutomaticMaskGenerator is not an nn.Module), so collect
    # them from `sam` explicitly when LoRA is enabled -- otherwise the optimizer would
    # only train STN and LoRA would never update.
    trainable = [p for p in model.parameters() if p.requires_grad]
    if args.lora_enable:
        trainable += [p for p in sam.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(trainable, lr=args.LR, weight_decay=args.weight_decay)

    # report trainable budget (STN + LoRA if enabled)
    tp = count_params(model)
    print('[trainable] total=%.3fM  trainable=%.3fM' % (tp['total'] / 1e6, tp['trainable'] / 1e6))

    for epoch in range(args.start_epoch, args.maxepoch):
        model.train()
        train(train_loader, model, optimizer, epoch,
              save_dir=join(TMP_DIR, 'epoch-%d-training-record' % epoch), log=log)
        model.eval()
        test(model, test_loader, epoch=epoch, test_list=test_list,
             save_dir=join(TMP_DIR, 'epoch-%d-testing-record-view' % epoch))


def train(train_loader, model, optimizer, epoch, save_dir, log):
    optimizer = step_lr_scheduler(optimizer, epoch)

    batch_time = Averagvalue()
    data_time = Averagvalue()
    losses = Averagvalue()

    l1_loss = nn.L1Loss(reduction='none')
    print(epoch, optimizer.state_dict()['param_groups'][0]['lr'])
    end = time.time()
    epoch_loss = []
    counter = 0

    for i, (image, labels, final_label, label_prob) in enumerate(train_loader):
        data_time.update(time.time() - end)
        image, labels, final_label, label_prob = image.cuda(), labels.cuda(), final_label.cuda(), label_prob.cuda()
        outputs, final_output, mask_edge, mask_edge_count = model(image)
        counter += 1

        if mask_edge is None or mask_edge_count is None:
            raise RuntimeError(
                "mask_edge/mask_edge_count is None. Ensure model is in train mode and provides SAM mask features.")

        w_mask = mask_edge
        xor_map = torch.logical_xor(mask_edge.bool(), final_label.bool()).float()
        mask_gt_01 = torch.sum((~w_mask.bool()).float() * xor_map)
        mask_gt_10 = torch.sum((w_mask.bool()).float() * xor_map)

        denom = mask_gt_01 + mask_gt_10
        hard_label_01 = ((~w_mask.bool()).float() * xor_map) * (mask_gt_10 / torch.clamp(denom, min=1e-6))

        if torch.any(mask_edge_count > 0):
            edge_count_mean = torch.mean(mask_edge_count[mask_edge_count > 0])
        else:
            edge_count_mean = torch.tensor(1.0, device=mask_edge_count.device, dtype=mask_edge_count.dtype)
        edge_count_mean = torch.clamp(edge_count_mean, min=1e-6)
        hard_label_10 = ((w_mask.bool()).float() * xor_map * (mask_edge_count / edge_count_mean) * (-1))
        label_prob_cos = torch.cos(torch.clamp(label_prob, 0, 1)) + hard_label_10

        loss = None
        differ_loss = None
        final_loss = cross_entropy_loss_RCF(final_output, final_label, label_prob_cos)
        if isinstance(outputs, (list, tuple)) and len(outputs) > 0:
            for index in range(len(outputs)):
                side_weight = None

                if loss is not None:
                    loss += cross_entropy_loss_RCF(outputs[index], labels[:, index:index + 1, :, :], side_weight)
                else:
                    loss = cross_entropy_loss_RCF(outputs[index], labels[:, index:index + 1, :, :], side_weight)
                for index_2 in range(index + 1, len(outputs)):
                    mask = torch.abs(labels[:, index:index + 1, :, :].sub(labels[:, index_2:index_2 + 1, :, :]))
                    weighted_loss = -1 * mask * l1_loss(outputs[index], outputs[index_2])
                    if differ_loss is not None:
                        differ_loss += weighted_loss.sum()
                    else:
                        differ_loss = weighted_loss.sum()
        if loss is None:
            loss = torch.tensor(0.0, device=image.device)
        if differ_loss is None:
            differ_loss = torch.tensor(0.0, device=image.device)

        loss = 0.5 * loss
        loss += final_loss
        loss += 0.1 * differ_loss

        loss.backward()

        # capture LoRA grad norm BEFORE optimizer.zero_grad() clears it.
        # With itersize=1, zero_grad() runs every iteration and sets .grad=None, so
        # scanning later (in the print block below) would always falsely report no grad.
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
            print(loss.item(), final_loss.item(), differ_loss.item())

            # D1 sanity: LoRA grad was captured right after backward (above), before zero_grad.
            # >0 means the LoRA adapters are genuinely receiving gradient this step.
            if args.lora_enable:
                print('[D1 LoRA grad-check] |grad|_sum=%.4f (snapshot before zero_grad; >0 => LoRA trains)' % lora_grad_sum)

            for index in range(len(outputs)):
                torchvision.utils.save_image(1 - outputs[index], join(save_dir, "iter-%d-rank-%d.jpg" % (i, index + 1)))
                torchvision.utils.save_image(1 - labels[:, index:index + 1, :, :],
                                             join(save_dir, "iter-%d-label_rank-%d.jpg" % (i, index + 1)))
            torchvision.utils.save_image(image, join(save_dir, "iter-%d-img.jpg" % (i)))
            torchvision.utils.save_image(1 - label_prob_cos, join(save_dir, "iter-%d-weight.jpg" % (i)))
            torchvision.utils.save_image(1 - mask_edge, join(save_dir, "iter-%d-mask_edge.jpg" % (i)))
            torchvision.utils.save_image(1 - final_output, join(save_dir, "iter-%d-final.jpg" % (i)))
            torchvision.utils.save_image(1 - final_label, join(save_dir, "iter-%d-label_final.jpg" % (i)))
            log.flush()

    # LoRA params live on the SAM image encoder, which is NOT under model.parameters()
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


def test(model, test_loader, epoch, test_list, save_dir):
    model.eval()
    if not isdir(save_dir):
        os.makedirs(save_dir)
    with torch.no_grad():
        for idx, (image) in enumerate(test_loader):
            image = image.cuda()
            _, outputs, _, _ = model(image)
            png = torch.squeeze(outputs.detach()).cpu().numpy()
            _, _, H, W = image.shape
            result = np.zeros((H + 1, W + 1))
            result[1:, 1:] = png
            filename = splitext(test_list[idx])[0]
            result_png = Image.fromarray((result * 255).astype(np.uint8))

            png_save_dir = os.path.join(save_dir, "png")
            mat_save_dir = os.path.join(save_dir, "mat")

            if not os.path.exists(png_save_dir):
                os.makedirs(png_save_dir)
            if not os.path.exists(mat_save_dir):
                os.makedirs(mat_save_dir)
            result_png.save(join(png_save_dir, "%s.png" % filename))
            io.savemat(join(mat_save_dir, "%s.mat" % filename), {'result': result}, do_compression=True)


def multiscale_test(model, test_loader, epoch, test_list, save_dir):
    model.eval()
    if not isdir(save_dir):
        os.makedirs(save_dir)
    scale = [0.6, 1, 1.6]
    with torch.no_grad():
        for idx, image in enumerate(test_loader):
            image = image[0]
            image_in = image.numpy().transpose((1, 2, 0))
            _, H, W = image.shape
            multi_fuse = np.zeros((H, W), np.float32)
            for k in range(0, len(scale)):
                im_ = cv2.resize(image_in, None, fx=scale[k], fy=scale[k], interpolation=cv2.INTER_LINEAR)
                im_ = im_.transpose((2, 0, 1))
                _, prob, _, _ = model(torch.unsqueeze(torch.from_numpy(im_).cuda(), 0))
                result = torch.squeeze(prob.detach()).cpu().numpy()
                fuse = cv2.resize(result, (W, H), interpolation=cv2.INTER_LINEAR)
                multi_fuse += fuse
            multi_fuse = multi_fuse / len(scale)

            result = np.zeros((H + 1, W + 1))
            result[1:, 1:] = multi_fuse
            filename = splitext(test_list[idx])[0]

            result_png = Image.fromarray((result * 255).astype(np.uint8))

            png_save_dir = os.path.join(save_dir, "png")
            mat_save_dir = os.path.join(save_dir, "mat")

            if not os.path.exists(png_save_dir):
                os.makedirs(png_save_dir)
            if not os.path.exists(mat_save_dir):
                os.makedirs(mat_save_dir)
            result_png.save(join(png_save_dir, "%s.png" % filename))
            io.savemat(join(mat_save_dir, "%s.mat" % filename), {'result': result}, do_compression=True)


if __name__ == '__main__':
    random_seed = 6666
    init_seeds(random_seed)
    main()
