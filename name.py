import os
import shutil
#将自定义样本集按u_2_net中读取的规则重命名

def rename_dataset_to_bj100(image_dir, label_dir, start_num=100461):
    # 1. 定义输出目录（使用绝对路径）
    output_img_dir = r"E:\data\BJ\512\image"
    output_lbl_dir = r"E:\data\BJ\512\label"
    
    # 确保输出目录存在
    os.makedirs(output_img_dir, exist_ok=True)
    os.makedirs(output_lbl_dir, exist_ok=True)
    
    # 2. 获取并排序所有影像和标签文件
    # sorted 保证了影像和标签文件的对应关系
    img_files = sorted([f for f in os.listdir(image_dir) if f.endswith('.jpg')])
    lbl_files = sorted([f for f in os.listdir(label_dir) if f.endswith('.json')])

    if len(img_files) != len(lbl_files):
        print(f"警告：影像数量({len(img_files)})与标签数量({len(lbl_files)})不一致！")
        return

    print(f"开始处理，起始编号将设定为: bj{start_num}")
    print(f"重命名后影像文件将输出到: {output_img_dir}")
    print(f"重命名后标签文件将输出到: {output_lbl_dir}")
    print(f"原文件将被保留在: {image_dir}")

    # 3. 遍历并复制重命名
    copied_count = 0
    for i, (img_name, lbl_name) in enumerate(zip(img_files, lbl_files)):
        # 核心逻辑：从 start_num 开始累加
        current_id = start_num + i

        # 构建新名称：bj + 编号 + 后缀
        new_img_name = f"bj{current_id}_sat.jpg"
        new_lbl_name = f"bj{current_id}_mask.json"

        old_img_path = os.path.join(image_dir, img_name)
        new_img_path = os.path.join(output_img_dir, new_img_name)  # 输出到新目录

        old_lbl_path = os.path.join(label_dir, lbl_name)
        new_lbl_path = os.path.join(output_lbl_dir, new_lbl_name)  # 输出到新目录

        # 执行复制（保留原文件）
        try:
            # 复制影像文件
            shutil.copy2(old_img_path, new_img_path)
            copied_count += 1
            print(f"复制并命名: {img_name} -> {new_img_name}")

            # 复制标签文件
            shutil.copy2(old_lbl_path, new_lbl_path)
            copied_count += 1
            print(f"复制并命名: {lbl_name} -> {new_lbl_name}")

        except FileExistsError:
            print(f"跳过：{new_img_name} 已存在。")
            continue
        except Exception as e:
            print(f"复制时出错: {e}")
            continue

    print(f"处理完成！")
    print(f"成功复制并重命名 {copied_count} 个文件")
    if img_files:
        print(f"示例：{img_files[0]} -> bj{start_num}_sat.jpg")


def rename_mask_files(mask_dir):
    """
    将mask目录中以"bj"开头的png文件中"_"后的"sat"改为"mask"
    """
    print(f"开始处理mask目录: {mask_dir}")
    
    # 获取目录中的所有文件
    files = os.listdir(mask_dir)
    
    # 筛选出以"bj"开头且以".png"结尾的文件
    target_files = [f for f in files if f.startswith("bj") and f.endswith(".png")]
    
    if not target_files:
        print("未找到符合条件的文件")
        return
    
    print(f"找到 {len(target_files)} 个符合条件的文件")
    
    renamed_count = 0
    for file_name in target_files:
        # 检查文件名是否包含"_sat"
        if "_sat" in file_name:
            # 构建新文件名，将"_sat"替换为"_mask"
            new_file_name = file_name.replace("_sat", "_mask")
            
            old_path = os.path.join(mask_dir, file_name)
            new_path = os.path.join(mask_dir, new_file_name)
            
            try:
                # 重命名文件
                os.rename(old_path, new_path)
                renamed_count += 1
                print(f"重命名: {file_name} -> {new_file_name}")
            except Exception as e:
                print(f"重命名时出错: {e}")
                continue
    
    print(f"处理完成！")
    print(f"成功重命名 {renamed_count} 个文件")


# --- 配置区 ---
# 原始功能：将样本集重命名为bj100格式
image_path = r"E:\data\BJ\clip"
label_path = r"E:\data\BJ\c_jsons"

# 起始编号设为 100461
# rename_dataset_to_bj100(image_path, label_path, start_num=100461)

# 新功能：重命名mask目录中的文件
mask_dir = r"E:\data\BJ\512\mask"
rename_mask_files(mask_dir)