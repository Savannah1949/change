import os
import json
import cv2
import numpy as np
from pathlib import Path

# --- 全局路径定义 ---
INPUT_DIR = r"E:\data\BJ\test\json"
OUTPUT_DIR = r"E:\data\BJ\test\mask"


def labelme_json_to_mask(json_path, output_dir):
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    height = data.get("imageHeight", 512)
    width = data.get("imageWidth", 512)
    mask = np.zeros((height, width), dtype=np.uint8)

    for shape in data.get("shapes", []):
        if shape["shape_type"] == "polygon":
            points = np.array(shape["points"], dtype=np.int32)
            cv2.fillPoly(mask, [points], color=255)

    output_path = os.path.join(output_dir, Path(json_path).stem + "mask.png")
    cv2.imwrite(output_path, mask)


def batch_convert():
    # 转换为绝对路径
    in_path = os.path.abspath(INPUT_DIR)
    out_path = os.path.abspath(OUTPUT_DIR)

    if not os.path.exists(in_path):
        print(f"找不到输入路径: {in_path}")
        return

    os.makedirs(out_path, exist_ok=True)

    json_files = list(Path(in_path).glob("*.json"))
    print(f"正在处理: {len(json_files)} 个文件...")

    for json_file in json_files:
        try:
            labelme_json_to_mask(str(json_file), out_path)
        except:
            continue  # 遇到错误直接跳过，保持界面简洁

    print("转换完成。")


if __name__ == "__main__":
    batch_convert()