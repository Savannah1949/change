import os
import numpy as np
from PIL import Image
import glob
#图像重采样，1024*1024转化为512*512

def fast_bilinear_resize(img_array, new_shape):
    """
    使用 NumPy 向量化实现的高效双线性插值
    """
    old_h, old_w, c = img_array.shape
    new_h, new_w = new_shape

    # 计算缩放因子
    scale_h = old_h / new_h
    scale_w = old_w / new_w

    # 生成目标图像的坐标网格
    y_idx, x_idx = np.indices((new_h, new_w))

    # 映射回原图坐标 (对齐中心)
    src_y = (y_idx + 0.5) * scale_h - 0.5
    src_x = (x_idx + 0.5) * scale_w - 0.5

    # 找到周围四个点的整数坐标
    y0 = np.floor(src_y).astype(int).clip(0, old_h - 2)
    x0 = np.floor(src_x).astype(int).clip(0, old_w - 2)
    y1 = y0 + 1
    x1 = x0 + 1

    # 计算距离权重 (u, v)
    u = src_y - y0
    v = src_x - x0

    # 增加维度以便与 RGB 通道广播运算
    u = u[:, :, np.newaxis]
    v = v[:, :, np.newaxis]

    # 提取四个邻近点的像素值
    ia = img_array[y0, x0]
    ib = img_array[y0, x1]
    ic = img_array[y1, x0]
    id = img_array[y1, x1]

    # 核心公式: f(i+u, j+v) = (1-u)(1-v)a + (1-u)vb + u(1-v)c + uvd
    resized = (1 - u) * (1 - v) * ia + (1 - u) * v * ib + u * (1 - v) * ic + u * v * id

    return resized.astype(np.uint8)

# --- 主程序 ---
input_dir = r"E:\data\BJ\image_1"
output_dir = r"E:\data\BJ\image"

# 获取目录下所有图片格式
valid_extensions = ("*.jpg", "*.jpeg", "*.png", "*.bmp")
files = []
for ext in valid_extensions:
    files.extend(glob.glob(os.path.join(input_dir, ext)))

print(f"找到 {len(files)} 张图片，开始处理...")

for file_path in files:
    try:
        # 1. 加载图片
        img = Image.open(file_path).convert('RGB')
        img_np = np.array(img)

        # 2. 调用算法缩放至 512x512
        resized_np = fast_bilinear_resize(img_np, (512, 512))

        # 3. 构造输出文件名 (加上前缀避免混淆)
        file_name = os.path.basename(file_path)
        save_path = os.path.join(output_dir, f"resized_{file_name}")

        # 4. 保存
        Image.fromarray(resized_np).save(save_path)
        print(f"已处理: {file_name}")

    except Exception as e:
        print(f"处理 {file_path} 出错: {e}")

print("\n所有任务已完成！")