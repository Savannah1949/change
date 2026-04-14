import os
import json
import cv2
import numpy as np
from pathlib import Path


def mask_to_image(mask, n_classes):
    """
    将预测掩码转换为可视化图像
    """
    if n_classes == 1 or n_classes == 2:
        # 二分类：输出黑白图
        out = (mask.astype(np.uint8)) * 255
        return Image.fromarray(out.astype(np.uint8))
    else:
        # 多分类：为每个类别分配颜色
        palette = np.random.randint(0, 255, size=(n_classes, 3), dtype=np.uint8)
        palette[0] = [0, 0, 0]  # 背景设为黑色
        color_mask = palette[mask.astype(np.uint8)]
        return Image.fromarray(color_mask)


def labelme_json_to_mask(json_path, output_dir):
    """
    将单个labelme JSON文件转换为掩码PNG文件
    """
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    # 获取图像尺寸
    height = data.get("imageHeight", 512)
    width = data.get("imageWidth", 512)

    # 创建空白掩码
    mask = np.zeros((height, width), dtype=np.uint8)

    # 处理所有多边形
    for shape in data.get("shapes", []):
        if shape["shape_type"] == "polygon":
            points = np.array(shape["points"], dtype=np.int32)
            cv2.fillPoly(mask, [points], color=255)
        # 可扩展支持其他形状类型

    # 构建输出文件名，添加"_mask"后缀
    base_name = Path(json_path).stem
    output_filename = f"{base_name}_mask.png"
    output_path = os.path.join(output_dir, output_filename)

    # 保存掩码
    cv2.imwrite(output_path, mask)
    print(f"✅ 已保存: {output_path}")


def batch_convert_labelme(json_dir, output_dir):
    """
    批量转换目录中的所有labelme JSON文件
    """
    # 确保输出目录存在
    os.makedirs(output_dir, exist_ok=True)

    # 遍历目录中的所有JSON文件
    for json_file in Path(json_dir).glob("*.json"):
        try:
            labelme_json_to_mask(str(json_file), output_dir)
        except Exception as e:
            print(f"⚠️ 处理 {json_file} 时出错: {e}")


if __name__ == "__main__":
    # 配置路径
    json_dir = r"E:\shenlou\samples_large\json"
    output_dir = r"E:\shenlou\samples_large\mask"

    print(f"开始转换JSON文件到掩码...")
    print(f"输入目录: {json_dir}")
    print(f"输出目录: {output_dir}")

    batch_convert_labelme(json_dir, output_dir)

    print("\n所有任务已完成！")
