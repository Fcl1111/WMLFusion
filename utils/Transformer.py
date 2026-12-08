import torch
import kornia
import kornia.geometry.transform as KT

class Transformer():
    def __init__(self, shift_n, rotate_n, flip_n):
        self.shift_n = shift_n
        self.rotate_n = rotate_n
        self.flip_n = flip_n

        self.shifts_row = torch.rand(self.shift_n) - 0.5  # -0.5 ~ 0.5
        self.shifts_col = torch.rand(self.shift_n) - 0.5
        self.theta_list = torch.rand(self.rotate_n) * 360  # 0~360 随机角度

    def apply(self, x):
        # 平移：传入提前生成的偏移量
        if self.shift_n > 0:
            x_shift = shift_random(x, self.shifts_row, self.shifts_col)
        
        # 旋转：传入提前生成的角度列表
        if self.rotate_n > 0:
            x_rotate = rotate_random(x, self.theta_list)
        
        # 翻转
        if self.flip_n > 0:
            x_flip = flip_random(x, self.flip_n)

        # 拼接
        if self.shift_n > 0:
            x = torch.cat((x, x_shift), 0)
        if self.rotate_n > 0:
            x = torch.cat((x, x_rotate), 0)
        if self.flip_n > 0:
            x = torch.cat((x, x_flip), 0)
        
        return x

def shift_random(x, shifts_row, shifts_col):
    H, W = x.shape[-2], x.shape[-1]
    x_list = []
    for sx, sy in zip(shifts_row, shifts_col):
        # 转换为整数偏移（像素）
        delta_row = int(round(sx.item() * H))
        delta_col = int(round(sy.item() * W))
        shifted = torch.roll(x, shifts=(delta_row, delta_col), dims=(-2, -1))
        x_list.append(shifted)
    return torch.cat(x_list, dim=0)

def rotate_random(data, theta_list):
    data_list = []
    for theta in theta_list:
        # 修复：使用KT.rotate
        rot = KT.rotate(data, theta.unsqueeze(0).type_as(data))
        data_list.append(rot)
    data = torch.cat(data_list, dim=0)
    return data

def flip_random(data, n_trans=3):
    assert n_trans <= 3, 'n_flip should less than 3'
    
    if n_trans >= 1:
        data1 = KT.hflip(data)
    if n_trans >= 2:
        data2 = KT.vflip(data)
        data1 = torch.cat((data1, data2), 0)
    if n_trans == 3:
        data1 = torch.cat((data1, KT.hflip(data2)), 0)        
    return data1

# 测试代码
if __name__ == "__main__":
    transformer = Transformer(shift_n=2, rotate_n=2, flip_n=2)
    x = torch.randn(1, 3, 64, 64)
    out = transformer.apply(x)
    print("输出shape:", out.shape)
