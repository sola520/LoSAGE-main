#!/user/bin/python
# coding=utf-8
import torch
import os, sys
import numpy as np
from PIL import Image
import argparse
import torch
import torch.nn.functional as F
from tqdm import *

from data.data_loader_granularity import BSDS_Loader, Multicue_Loader, NYUD_Loader

MODEL_NAME = "model.losage_vit"
import importlib

Model = importlib.import_module(MODEL_NAME)

from torch.utils.data import DataLoader
from os.path import join, split, isdir, splitext, split, abspath, dirname
import scipy.io as io
import random
from segment_anything import sam_model_registry, SamAutomaticMaskGenerator, SamAutomaticMaskGeneratorForTest
from segment_anything.modeling.lora_adapter import apply_lora_to_sam, enable_encoder_checkpointing

parser = argparse.ArgumentParser(description='Test')
parser.add_argument('--device', default="0", type=str, help='the GPU ids')
parser.add_argument('--sam_type', default="vit_l", type=str, help='type of sam model')
parser.add_argument('--sam_ckpt', default="./segment_anything/ckpt/sam_vit_l_0b3195.pth", type=str,
                    help='ckpt path of sam model')
parser.add_argument('--dataset', help='root folder of dataset', default='/mnt/e/DATA/BSDS-UAED')
# parser.add_argument('--dataset', help='root folder of dataset', default='data_path/multicue')
# parser.add_argument('--dataset', help='root folder of dataset', default='data_path/NYUD')
# parser.add_argument('--fold', default='3', type=str,
#                     help='fold')
parser.add_argument('--output_dir', help='root folder of output', default='./output/sauge/8.22/')
parser.add_argument('--model_path', default="./ckpt/8.22/epoch-19-checkpoint.pth", type=str,
                    help='the path of check point')
parser.add_argument('--use_cgm', default=1, type=int, choices=[0, 1])
parser.add_argument('--use_dgc', default=1, type=int, choices=[0, 1])
# ---- LoRA inference: these MUST match the checkpoint's training config ----
parser.add_argument('--lora_enable', default=1, type=int, choices=[0, 1],
                    help='1 = checkpoint was LoRA-trained; rebuild & load the adapters')
parser.add_argument('--lora_r', default=4, type=int, help='LoRA rank (match training)')
parser.add_argument('--lora_alpha', default=8, type=int, help='LoRA alpha (match training)')
parser.add_argument('--lora_blocks', default="all", type=str,
                    help='which ViT blocks (match training): "all" | "global" | comma list')
parser.add_argument('--lora_modules', default="qkv,proj", type=str,
                    help='which linears (match training): comma list from {qkv,proj,mlp_fc1,mlp_fc2}')
# must match training's --lora_checkpoint: it wraps encoder blocks in a checkpointing
# wrapper, which adds a ".block." segment to the lora state_dict keys.
parser.add_argument('--lora_checkpoint', default=1, type=int, choices=[0, 1],
                    help='1 = wrap encoder blocks in checkpointing wrapper (MUST match training; '
                         'adds a .block. segment to lora state_dict keys). 0 = off')
# MuGE-style multi-granularity output: interpolate the 3 side outputs (coarse/middle/fine)
# across alpha=[0..1] and dump each to save_dir/<alpha>/{png,mat}, for multi-granularity
# OIS eval via eval_result/best_ods_ois.py (model_name=[0,0.1,...,1]).
parser.add_argument('--multi_granularity', default=1, type=int, choices=[0, 1],
                    help='1 = also dump multi-granularity outputs to save_dir/<alpha>/{png,mat}; '
                         '0 = definite (final_output) only')
args = parser.parse_args()

os.environ["CUDA_VISIBLE_DEVICES"] = args.device


def init_seeds(seed=0, cuda_deterministic=True):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def save_checkpoint(state, filename='checkpoint.pth'):
    torch.save(state, filename)


def main():
    sam = sam_model_registry[args.sam_type](checkpoint=args.sam_ckpt)
    for name, parameter in sam.named_parameters():
        parameter.requires_grad = False
    # if the checkpoint was LoRA-trained, rebuild the SAME adapter structure before loading.
    if args.lora_enable:
        lora_stats = apply_lora_to_sam(
            sam, r=args.lora_r, alpha=args.lora_alpha,
            blocks=args.lora_blocks, modules=args.lora_modules, dropout=0.0)
        print('[LoRA] reconstructed adapters:', lora_stats)
        # Mirror training's structure: train_test3 wraps encoder blocks in a gradient-
        # checkpointing wrapper (default --lora_checkpoint=1), inserting a ".block." segment
        # into state_dict keys. The saved lora_state_dict therefore carries keys like
        # image_encoder.blocks.<i>.block.attn.qkv.lora_A.weight. demo MUST rebuild the same
        # wrapper, or load_state_dict reports every lora key as "unexpected" and 0 are applied.
        if args.lora_checkpoint:
            ck_stats = enable_encoder_checkpointing(sam)
            print('[LoRA] encoder checkpointing (structure mirror):', ck_stats)
    sam.cuda()
    num_gpus = torch.cuda.device_count()
    mask_generator = SamAutomaticMaskGeneratorForTest(sam)
    args.cuda = True
    test_dataset = BSDS_Loader(root=args.dataset, split="test")
    # test_dataset = Multicue_Loader(type='edges', fold=args.fold, root=args.dataset,  split= "test")
    # test_dataset = NYUD_Loader(root=args.dataset,  split= "test")
    test_loader = DataLoader(
        test_dataset, batch_size=1,
        num_workers=4, drop_last=True, shuffle=False)
    # with open('data_path/test_edges_all_{}.lst'.format(args.fold), 'r') as f:
    #     test_list = f.readlines()
    # with open('data_path/multicue/test_edges_all.lst', 'r') as f:
    #     test_list = f.readlines()
    # with open('data_path/NYUD/image-test.lst') as f:
    #     test_list = f.readlines()
    with open('{}/test.lst'.format(args.dataset)) as f:
        test_list = f.readlines()
    test_list = [split(i.rstrip())[1] for i in test_list]
    assert len(test_list) == len(test_loader), "%d vs %d" % (len(test_list), len(test_loader))

    # model
    model = Model.SAUGE(
        args,
        sam_generator=mask_generator,
        mode='eval',
        use_cgm=bool(args.use_cgm),
        use_dgc=bool(args.use_dgc),
    ).cuda()
    ckpt = torch.load(args.model_path, weights_only=True)
    checkpoint = ckpt['state_dict']
    weights_dict = {}
    for k, v in checkpoint.items():
        new_k = k.replace('module.', '')
        new_k = new_k.replace('decoder.', 'STN.')
        new_k = new_k.replace('STN.edgeflow_post_fuse.', 'STN.dgc_post_fuse.')
        new_k = new_k.replace('STN.edgeflow_mask.', 'STN.dgc_mask.')
        new_k = new_k.replace('STN.scfm.', 'STN.cgm.')
        weights_dict[new_k] = v

    missing, unexpected = model.load_state_dict(weights_dict, strict=False)
    if len(missing) > 0:
        print(f"Missing keys: {len(missing)}")
    if len(unexpected) > 0:
        print(f"Unexpected keys: {len(unexpected)}")

    # load LoRA weights if the checkpoint carries them (saved by train_test3 as 'lora_state_dict').
    # LoRA sits on the SAM image encoder, reachable via model.sam_generator.model.predictor.model.
    if args.lora_enable and ('lora_state_dict' in ckpt) and ckpt['lora_state_dict']:
        _sam = model.sam_generator.model.predictor.model
        _missing, _unexpected = _sam.load_state_dict(ckpt['lora_state_dict'], strict=False)
        print(f"[LoRA] loaded {len(ckpt['lora_state_dict'])} lora tensors "
              f"(missing={len(_missing)}, unexpected={len(_unexpected)})")
        # unexpected=0 is the real success signal: every saved lora key found its slot.
        # (missing is expected -- those are frozen SAM base weights loaded from sam_vit_l,
        # not the lora checkpoint, so they're absent here on purpose.)
        if len(_unexpected) > 0:
            print(f"[LoRA] WARNING: {len(_unexpected)} lora keys did NOT match the model "
                  f"(expected 0). Structure mismatch -- demo's --lora_checkpoint must match "
                  f"training's. LoRA is effectively zero-init (identity) right now. "
                  f"e.g. unexpected: {_unexpected[:3]}")
    elif args.lora_enable:
        print("[LoRA] WARNING: --lora_enable=1 but checkpoint has no 'lora_state_dict'; "
              "LoRA stays zero-init (identity). Ensure this checkpoint was LoRA-trained "
              "with the FIXED train_test3.")
    model.eval()

    total_params = sum(p.numel() for p in model.parameters())
    total_params += sum(p.numel() for p in model.buffers())
    print(f'{total_params:,} total parameters.')
    print(f'{total_params / (1024 * 1024):.2f}M total parameters.')
    total_trainable_params = sum(
        p.numel() for p in model.parameters() if p.requires_grad)
    print(f'{total_trainable_params:,} training parameters.')
    print(f'{total_trainable_params / (1024 * 1024):.2f}M training parameters.')

    alpha = 0
    test(model, test_loader, alpha=alpha, test_list=test_list,
         save_dir=join(args.output_dir, 'predict-view'), bsds=True,
         multi_granularity=bool(args.multi_granularity))


def test(model, test_loader, alpha, test_list, save_dir, bsds, multi_granularity=True):
    model.eval()
    # MuGE-style multi-granularity levels: alpha=0 -> coarse side, 0.5 -> middle, 1.0 -> fine.
    alpha_list = [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
    if not isdir(save_dir):
        os.makedirs(save_dir)
    for idx, (image) in enumerate(tqdm(test_loader)):
        image = image.cuda()
        with torch.no_grad():
            # outputs = [side_res_1(coarse), side_res_2(middle), side_res_3(fine)], each sigmoid->[0,1]
            outputs, final_output, _, _ = model(image)
        _, _, H, W = image.shape

        # ---- definite (final fused) output -> save_dir/{png,mat} ----
        png = torch.squeeze(final_output.detach()).cpu().numpy()
        if not bsds:
            result = png
        else:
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

        # ---- multi-granularity outputs (for MuGE-style OIS eval) -> save_dir/<alpha>/{png,mat} ----
        # linearly blend between coarse/middle/fine side outputs; alpha=0 -> coarse, 0.5 -> middle, 1.0 -> fine.
        if multi_granularity:
            for a in alpha_list:
                if a <= 0.5:
                    p1 = a / 0.5
                    any_output = p1 * outputs[1] + (1 - p1) * outputs[0]
                else:
                    p1 = (a - 0.5) / 0.5
                    any_output = p1 * outputs[2] + (1 - p1) * outputs[1]
                any_output = torch.clamp(any_output, 0, 1)
                g_png = torch.squeeze(any_output.detach()).cpu().numpy()
                if not bsds:
                    g_result = g_png
                else:
                    g_result = np.zeros((H + 1, W + 1))
                    g_result[1:, 1:] = g_png
                g_result_png = Image.fromarray((g_result * 255).astype(np.uint8))

                g_png_dir = os.path.join(save_dir, str(a), "png")
                g_mat_dir = os.path.join(save_dir, str(a), "mat")

                if not os.path.exists(g_png_dir):
                    os.makedirs(g_png_dir)
                if not os.path.exists(g_mat_dir):
                    os.makedirs(g_mat_dir)
                g_result_png.save(join(g_png_dir, "%s.png" % filename))
                io.savemat(join(g_mat_dir, "%s.mat" % filename), {'result': g_result}, do_compression=True)

def multicue_test(model, test_loader, epoch, test_list, save_dir):
    alpha_list = [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
    for idx, image in enumerate(tqdm(test_loader)):
        line=test_list[idx].strip("\n").split("\t")
        image = image.cuda()
        with torch.no_grad():
            
            batch_size, _, h_img, w_img = image.size()
            h_crop = 512
            w_crop = 512
            h_stride = 300
            w_stride = 200
            
            h_grids = max(h_img - h_crop + h_stride - 1, 0) // h_stride + 1
            w_grids = max(w_img - w_crop + w_stride - 1, 0) // w_stride + 1
            preds = image.new_zeros((batch_size, 1, h_img, w_img))
            preds_corase = image.new_zeros((batch_size, 1, h_img, w_img))
            preds_middle = image.new_zeros((batch_size, 1, h_img, w_img))
            preds_fine = image.new_zeros((batch_size, 1, h_img, w_img))
            count_mat = image.new_zeros((batch_size, 1, h_img, w_img))
            for h_idx in range(h_grids):
                for w_idx in range(w_grids):
                    y1 = h_idx * h_stride
                    x1 = w_idx * w_stride
                    y2 = min(y1 + h_crop, h_img)
                    x2 = min(x1 + w_crop, w_img)
                    y1 = max(y2 - h_crop, 0)
                    x1 = max(x2 - w_crop, 0)
                    crop_img = image[:, :, y1:y2, x1:x2]
                    with torch.no_grad():
                        multi_outputs, outputs, _, _= model(crop_img)
                    preds += F.pad(outputs,
                                (int(x1), int(preds.shape[3] - x2), int(y1),
                                int(preds.shape[2] - y2)))
                    preds_corase += F.pad(multi_outputs[0],
                                (int(x1), int(preds_corase.shape[3] - x2), int(y1),
                                int(preds_corase.shape[2] - y2)))
                    preds_middle += F.pad(multi_outputs[1],
                                (int(x1), int(preds_middle.shape[3] - x2), int(y1),
                                int(preds_middle.shape[2] - y2)))
                    preds_fine += F.pad(multi_outputs[2],
                                (int(x1), int(preds_fine.shape[3] - x2), int(y1),
                                int(preds_fine.shape[2] - y2)))
                    count_mat[:, :, y1:y2, x1:x2] += 1
            assert (count_mat == 0).sum() == 0
            preds = preds / count_mat
            preds_corase = preds_corase / count_mat
            preds_middle = preds_middle / count_mat
            preds_fine = preds_fine / count_mat

            result=torch.squeeze(preds.detach()).cpu().numpy()
            result_c=torch.squeeze(preds_corase.detach()).cpu().numpy()
            result_m=torch.squeeze(preds_middle.detach()).cpu().numpy()
            result_f=torch.squeeze(preds_fine.detach()).cpu().numpy()

            filename = splitext(test_list[idx])[0]
            result_png = Image.fromarray((result * 255).astype(np.uint8))

            png_save_dir=os.path.join(save_dir,"png")
            mat_save_dir=os.path.join(save_dir,"mat")
            os.makedirs(png_save_dir,exist_ok=True)
            os.makedirs(mat_save_dir,exist_ok=True)
            result_png.save(join(png_save_dir, "%s.png" % filename))
            io.savemat(join(mat_save_dir, "%s.mat" % filename),{'result':result},do_compression=True)


            # multi-granularity output
            for alpha in alpha_list:
                if alpha <= 0.5:
                    percent_1 = alpha / 0.5
                    percent_2 = 1 - percent_1
                    any_output = percent_1 * result_m + percent_2 * result_c
                    any_output = np.clip(any_output, 0, 1)
                else:
                    percent_1 = (alpha - 0.5) / 0.5
                    percent_2 = 1 - percent_1
                    any_output = percent_1 * result_f + percent_2 * result_m
                    any_output = np.clip(any_output, 0, 1)

                filename = splitext(test_list[idx])[0]
                result_png = Image.fromarray((any_output * 255).astype(np.uint8))
                
                png_save_dir=os.path.join(save_dir, str(alpha),"png")
                mat_save_dir=os.path.join(save_dir, str(alpha),"mat")

                if not os.path.exists(png_save_dir):
                    os.makedirs(png_save_dir)

                if not os.path.exists(mat_save_dir):
                    os.makedirs(mat_save_dir)
                result_png.save(join(png_save_dir, "%s.png" % filename))
                io.savemat(join(mat_save_dir, "%s.mat" % filename),{'result':any_output},do_compression=True)

if __name__ == '__main__':
    random_seed = 6666
    init_seeds(random_seed)
    main()

