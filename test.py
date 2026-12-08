from datasets.dataset_msrs import MSRS_dataset, Generator
from utils.common import YCbCr2RGB, tensor2img, save_img_single
from torch.utils.data import DataLoader
from tqdm import tqdm
from torchvision import transforms
import argparse
import os
import torch
import torch.nn as nn
from models.WBFusion14_s_1 import UNet  ##########change model here##########
import numpy as np


# MSRS RoadScene TNO M3FD FMB MRI_CT MRI_PET MRI_SPECT
def test_fusion(args):
    save_dir = './output/MSRS_size=128_weight=5_t_model_idx=14_s_1/MSRS'
    os.makedirs(save_dir, exist_ok=True)
    fusion_model_path = './output/MSRS_size=128_weight=5_t_model_idx=14_s_1/epoch_100.pth'
    # fusion_model_path = '/home/ywd/fcl/SFMFusion/epoch_29.pth'

    net = UNet(
        in_chn=1,
        wf=16,
        n_l_blocks=[1, 1, 2],
        n_h_blocks=[1, 1, 1],
        ffn_scale=2,
    ).cuda()

    net.load_state_dict(torch.load(fusion_model_path))

    net.eval()
    print('net load done!')
    
    test_dataset = MSRS_dataset(base_dir=args.root_path, split="test",
                                transform=transforms.Compose(
                                    [Generator()]))

    test_loader = DataLoader(
        dataset=test_dataset,
        batch_size=1,
        shuffle=False,   
        num_workers=16,
        pin_memory=True,
        drop_last=False,
    )
    test_loader.n_iter = len(test_loader)
    test_bar = tqdm(test_loader)
    with torch.no_grad():
        latency_list = []
        for i_batch, sampled_batch in enumerate(test_bar):
            # 获取原始图像和尺寸
            image_vis_y_batch, image_ir_batch = sampled_batch['image_vis_y'], sampled_batch['image_ir']
            original_size = image_vis_y_batch.shape[-2:]  # (H, W)

            # 确保图像尺寸是8的倍数，裁剪多余部分
            def crop_to_multiple_of_8(tensor):
                H, W = tensor.shape[-2:]
                new_H = H - (H % 8)  # 裁剪到8的倍数
                new_W = W - (W % 8)  # 裁剪到8的倍数
                return tensor[..., :new_H, :new_W]  # 裁剪多余的部分

            # 裁剪可见光和红外图像到8的倍数
            image_vis_y_batch = crop_to_multiple_of_8(image_vis_y_batch).cuda()
            image_ir_batch = crop_to_multiple_of_8(image_ir_batch).cuda()

            # 同样裁剪色度分量+++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
            image_vis_cb, image_vis_cr = sampled_batch['image_vis_cb'], sampled_batch['image_vis_cr']
            image_vis_cb, image_vis_cr = image_vis_cb.cuda(), image_vis_cr.cuda()

            #测量时间
            t0 = torch.cuda.Event(enable_timing=True)
            t1 = torch.cuda.Event(enable_timing=True)
            t0.record()
            # 执行模型推理
            fuse_y = net(image_ir_batch,image_vis_y_batch, image_ir_batch+image_vis_y_batch)
            # fuse_y = net(image_ir_batch,image_vis_y_batch, image_ir_batch)
            t1.record()
            torch.cuda.synchronize()
            cost_ms = t0.elapsed_time(t1)
            latency_list.append(cost_ms)

            # 插值回原始尺寸
            fuse_y_resized = torch.nn.functional.interpolate(fuse_y, size=original_size, mode='bilinear',
                                                             align_corners=False)

            # 将 YCbCr 转换为 RGB 图像====================================================
            fuse_img = YCbCr2RGB(fuse_y_resized, image_vis_cb, image_vis_cr)
            # fuse_img = fuse_y_resized

            # 保存图像
            name = sampled_batch['name']
            for k in range(len(name)):
                img_name = name[k]
                save_path = os.path.join(save_dir, img_name)
                single_fuse_img = tensor2img(fuse_img[k])
                save_img_single(single_fuse_img, save_path)

    # 输出统计结果
    latency_arr = np.array(latency_list)
    print(f"\n==== Latency Result (only net forward) ====")
    print(f"Mean latency: {latency_arr.mean():.2f} ms")
    print(f"Median latency: {np.median(latency_arr):.2f} ms")
    print(f"Min latency: {latency_arr.min():.2f} ms")
    print(f"Max latency: {latency_arr.max():.2f} ms")
    print(f"FPS (median): {1000.0 / np.median(latency_arr):.2f}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root_path', type=str, default='/home/ywd/fcl/M3FD_split')  ##########change here##########
    args = parser.parse_args()
    test_fusion(args)

    print("Test Done!")
