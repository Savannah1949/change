import os
from PIL import Image


def split_images():
    # 定义绝对路径
    input_dir = r"E:\data\BJ\1024"
    output_dir = r"E:\data\BJ\clip"

    # 支持的图片格式
    valid_extensions = ('.jpg', '.jpeg', '.JPG', '.JPEG')

    # 遍历文件夹
    for file_name in os.listdir(input_dir):
        if file_name.endswith(valid_extensions):
            img_path = os.path.join(input_dir, file_name)

            with Image.open(img_path) as img:
                # 确保图片尺寸是 1024x1024
                if img.size == (1024, 1024):
                    # 定义四个区域的坐标 (左, 上, 右, 下)
                    boxes = {
                        "top_left": (0, 0, 512, 512),
                        "top_right": (512, 0, 1024, 512),
                        "bottom_left": (0, 512, 512, 1024),
                        "bottom_right": (512, 512, 1024, 1024)
                    }

                    base_name = os.path.splitext(file_name)[0]

                    for suffix, box in boxes.items():
                        # 裁剪并保存
                        cropped_img = img.crop(box)
                        save_path = os.path.join(output_dir, f"{base_name}_{suffix}.jpg")
                        cropped_img.save(save_path, quality=95)  # 保持较高质量

                    print(f"处理完成: {file_name}")
                else:
                    print(f"跳过非1024尺寸图片: {file_name} (尺寸: {img.size})")


if __name__ == "__main__":
    split_images()
    print("--- 所有任务处理完毕 ---")