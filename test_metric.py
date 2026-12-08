import os
import numpy as np
from Evaluator import Evaluator,image_read_cv2
from tqdm import tqdm
from multiprocessing import Pool, cpu_count  # 新增：多进程加速
# ====================== 配置项 ======================
model_name = "fusionmamba_t"  # 模型名称
test_folder = '/home/ywd/fcl/MSRS/test'
result_folder = '/home/ywd/fcl/FusionMamba/outputs_color/MSRS_t'
# result_folder = '/home/ywd/fcl/DAFusion/Output'
output_file = f'./metrics/{model_name}.txt'
# ====================================================

# 定义单张图片计算函数
def compute_metrics(img_name):
    try:
        # 读取图像
        ir = image_read_cv2(os.path.join(test_folder, "ir", img_name), 'GRAY')
        vi = image_read_cv2(os.path.join(test_folder, "vi", img_name), 'GRAY')
        fi = image_read_cv2(os.path.join(result_folder, img_name.split('.')[0] + ".png"), 'GRAY')

        # 计算9个指标
        en = Evaluator.EN(fi)
        sd = Evaluator.SD(fi)
        sf = Evaluator.SF(fi)
        ag = Evaluator.AG(fi)
        mi = Evaluator.MI(fi, ir, vi)
        scd = Evaluator.SCD(fi, ir, vi)
        viff = Evaluator.VIFF(fi, ir, vi)
        qabf = Evaluator.Qabf(fi, ir, vi)
        ssim = Evaluator.SSIM(fi, ir, vi)

        return np.array([en, sd, sf, ag, mi, scd, viff, qabf, ssim])
    except:
        print(f"出错文件：{img_name}")
        return np.zeros(9)

if __name__ == '__main__':
    # 获取所有图片名
    img_names = os.listdir(os.path.join(test_folder, "ir"))
    total_num = len(img_names)
    print(f"总计测试图片：{total_num} 张")

    # ====================== 多进程加速核心 ======================
    num_workers = cpu_count() - 1
    print(f"使用 CPU 核心数：{num_workers}")
    with Pool(processes=num_workers) as pool:
        results = list(tqdm(pool.imap(compute_metrics, img_names), total=total_num))

    # 汇总所有结果
    metric_result = np.sum(results, axis=0) / total_num

    # 写入文件
    with open(output_file, 'w') as f:
        f.write(f"The test result of {model_name} :\n")
        f.write("\t\t EN\t SD\t SF\t AG\t MI\t SCD\t VIF\t Qabf\t SSIM\n")
        f.write('epoch:' + '\t'
                + str(np.round(metric_result[0], 2)) + '\t'
                + str(np.round(metric_result[1], 2)) + '\t'
                + str(np.round(metric_result[2], 2)) + '\t'
                + str(np.round(metric_result[3], 2)) + '\t'
                + str(np.round(metric_result[4], 2)) + '\t'
                + str(np.round(metric_result[5], 2)) + '\t'
                + str(np.round(metric_result[6], 2)) + '\t'
                + str(np.round(metric_result[7], 2)) + '\t'
                + str(np.round(metric_result[8], 2)) + '\t'
                + '\n')
        f.write("=" * 80 + '\n')

    print("计算完成！指标已保存到：", output_file)
