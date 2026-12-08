"""Profile SFMFusion's WBFusion14_s_1 model with THOP.

Run from this directory in the project's CUDA environment:
    python testflops.py
"""
import os

import torch
from thop import profile

from models.WBFusion14_s_1 import UNet


CHECKPOINT = os.path.join(
    "output", "MSRS_size=128_weight=5_t_model_idx=14_s_1", "epoch_100.pth"
)
BATCH_SIZE = 1
HEIGHT = 480
WIDTH = 640


def main():
    if not torch.cuda.is_available():
        raise RuntimeError(
            "SFMFusion requires CUDA because its selective_scan kernel is CUDA-only."
        )

    device = torch.device("cuda")
    model = UNet(
        in_chn=1,
        wf=16,
        n_l_blocks=[1, 1, 2],
        n_h_blocks=[1, 1, 1],
        ffn_scale=2,
    ).to(device)
    model.load_state_dict(torch.load(CHECKPOINT, map_location=device))
    model.eval()

    ir = torch.randn(BATCH_SIZE, 1, HEIGHT, WIDTH, device=device)
    vi = torch.randn(BATCH_SIZE, 1, HEIGHT, WIDTH, device=device)
    inp_img = ir + vi

    with torch.no_grad():
        macs, thop_params = profile(
            model, inputs=(ir, vi, inp_img), verbose=False
        )


    print("\n" + "=" * 60)
    print(f"SFMFusion WBFusion14_s_1 @ {HEIGHT}x{WIDTH}, batch={BATCH_SIZE}")
    print(f"FLOPs           : {macs / 1e9:.3f} G")
    print(f"THOP Params    : {thop_params / 1e6:.3f} M")
    print("=" * 60)


if __name__ == "__main__":
    main()
