import torch
import torch.nn.functional as F
import numpy as np
import cv2

# ======================== 工具函数 ========================
def sobel_gradient(img: torch.Tensor):
    B, C, H, W = img.shape
    sobel_x = torch.Tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]]).view(1,1,3,3).to(img.device)
    sobel_y = torch.Tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]]).view(1,1,3,3).to(img.device)
    grad_x = F.conv2d(img, sobel_x, padding=1)
    grad_y = F.conv2d(img, sobel_y, padding=1)
    return torch.sqrt(grad_x ** 2 + grad_y ** 2 + 1e-8)

def compute_vis_clarity(vis_img, kernel_size=5):
    grad = sobel_gradient(vis_img)
    grad_max = F.max_pool2d(grad, kernel_size, stride=1, padding=kernel_size//2)
    grad_min = -F.max_pool2d(-grad, kernel_size, stride=1, padding=kernel_size//2)
    clarity_norm = (grad - grad_min) / (grad_max - grad_min + 1e-8)
    return torch.clamp(clarity_norm * vis_img, 0, 1)

def compute_ir_saliency(ir_img):
    B, C, H, W = ir_img.shape
    ir_saliency = torch.zeros_like(ir_img)
    for b in range(B):
        ir_np = (ir_img[b,0].cpu().numpy() * 255).astype(np.uint8)
        thr, binary = cv2.threshold(ir_np, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        binary = torch.from_numpy(binary / 255.).float().to(ir_img.device)
        ir_patch = ir_img[b,0]
        ir_norm = (ir_patch - ir_patch.min()) / (ir_patch.max() - ir_patch.min() + 1e-8)
        ir_saliency[b,0] = ir_norm * binary
    return ir_saliency

def compute_complement_confidence(clarity_vis, saliency_ir):
    return (1 - clarity_vis) * saliency_ir

def image_to_patches(feat_map, patch_size=8):
    B, C, H, W = feat_map.shape
    patches = F.unfold(feat_map, kernel_size=patch_size, stride=patch_size)
    patches = patches.permute(0, 2, 1).reshape(B, -1, C, patch_size, patch_size)
    patch_conf = patches.mean(dim=[2,3,4])
    return patches, patch_conf

# ======================== 正负样本生成（已修复语法错误） ========================
def generate_positive_negative_pairs(vis_patches, ir_patches, patch_conf):
    B, N = patch_conf.shape
    pos_vis_list, pos_ir_list = [], []
    neg_vis_list, neg_ir_list = [], []

    for b in range(B):
        conf = patch_conf[b]
        pos_idx = conf.argsort(descending=True)[:max(8, N//5)]
        neg_idx = conf.argsort(descending=False)[:max(8, N//5)]
        num = min(len(pos_idx), len(neg_idx))

        v_pos = vis_patches[b, pos_idx[:num]]
        i_pos = ir_patches[b, pos_idx[:num]]
        pos_vis_list.append(v_pos)
        pos_ir_list.append(i_pos)

        v_neg = vis_patches[b, neg_idx[:num]]
        i_neg = ir_patches[b, neg_idx[:num]]
        neg_vis_list.append(v_neg)
        neg_ir_list.append(i_neg)

        shuffle_idx = neg_idx[torch.randperm(len(neg_idx))]
        i_neg_shuffle = ir_patches[b, shuffle_idx[:num]]
        neg_vis_list.append(v_neg)
        neg_ir_list.append(i_neg_shuffle)

    if len(pos_vis_list) == 0:
        pos_vis = torch.randn(8, 1, 8, 8).to(vis_patches.device)
        pos_ir = torch.randn(8, 1, 8, 8).to(vis_patches.device)
    else:
        pos_vis = torch.cat(pos_vis_list)
        pos_ir = torch.cat(pos_ir_list)

    if len(neg_vis_list) == 0:
        neg_vis = torch.randn(16, 1, 8, 8).to(vis_patches.device)
        neg_ir = torch.randn(16, 1, 8, 8).to(vis_patches.device)
    else:
        neg_vis = torch.cat(neg_vis_list)
        neg_ir = torch.cat(neg_ir_list)

    labels = torch.cat([torch.ones(pos_vis.shape[0]), torch.zeros(neg_vis.shape[0])])
    return (pos_vis, pos_ir), (neg_vis, neg_ir), labels

# ======================== 主流程 ========================
def contrastive_sample_generator(vis_img, ir_img, patch_size=8):
    clarity = compute_vis_clarity(vis_img)
    saliency = compute_ir_saliency(ir_img)
    conf_map = compute_complement_confidence(clarity, saliency)

    vis_patches, _ = image_to_patches(vis_img, patch_size)
    ir_patches, _ = image_to_patches(ir_img, patch_size)
    _, patch_conf = image_to_patches(conf_map, patch_size)

    pos_pairs, neg_pairs, labels = generate_positive_negative_pairs(vis_patches, ir_patches, patch_conf)
    return pos_pairs, neg_pairs, labels, conf_map

# ======================== 真实图像读取函数 ========================
def load_image(path):
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"❌ 无法读取图片，请检查路径是否正确：{path}")
    
    # 【关键】不强行 resize，保持原图大小！
    img = img.astype(np.float32) / 255.0
    img_tensor = torch.from_numpy(img).unsqueeze(0).unsqueeze(0)  # [1,1,H,W]
    return img_tensor

# ======================== 真实数据测试 ========================
if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"

    vis_path = r"D:\experiment\adaptive\00099D_vi.png"
    ir_path  = r"D:\experiment\adaptive\00099D_ir.png"

    vis = load_image(vis_path).to(device)
    ir  = load_image(ir_path).to(device)

    pos, neg, labels, conf_map = contrastive_sample_generator(vis, ir)

    print("="*50)
    print("✅ 真实图像测试运行成功！")
    print(f"正样本数量：{pos[0].shape[0]}")
    print(f"负样本数量：{neg[0].shape[0]}")
    print(f"标签 shape：{labels.shape}")
    print(f"置信图 shape：{conf_map.shape}")
    print("="*50)

    conf_np = conf_map[0,0].cpu().numpy()
    conf_np = (conf_np * 255).astype(np.uint8)
    cv2.imwrite("confidence_map.png", conf_np)
    print("✅ 置信度热力图已保存为：confidence_map.png")