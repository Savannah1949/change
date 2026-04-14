import os
import math
import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

MODEL_PATH = r'E:\U-2-Net-master\saved_models\U2NETP\U2NETP_epoch_100.pth'

def load_checkpoint_weights(model_path):
    """
    直接加载 checkpoint / state_dict
    不依赖模型定义
    """
    ckpt = torch.load(model_path, map_location='cpu')

    # 常见保存格式兼容
    if isinstance(ckpt, dict):
        if 'state_dict' in ckpt:
            state_dict = ckpt['state_dict']
        elif 'model' in ckpt and isinstance(ckpt['model'], dict):
            state_dict = ckpt['model']
        else:
            # 很可能 ckpt 本身就是 state_dict
            state_dict = ckpt
    else:
        raise ValueError("该 .pth 文件不是常见的 state_dict/checkpoint 格式，可能保存的是整个模型对象。")

    # 去掉 DataParallel 产生的 module. 前缀
    cleaned_state_dict = {}
    for k, v in state_dict.items():
        if isinstance(v, torch.Tensor):
            new_k = k.replace('module.', '')
            cleaned_state_dict[new_k] = v

    return cleaned_state_dict

def extract_conv_weights_from_state_dict(state_dict, only_4d=True):
    """
    从 state_dict 中提取卷积权重
    Conv2d.weight 通常是 4 维: [out_c, in_c, kH, kW]
    """
    layer_weights = []

    for name, tensor in state_dict.items():
        if not isinstance(tensor, torch.Tensor):
            continue

        # 通常只看 weight
        if not name.endswith('weight'):
            continue

        # 只保留4维卷积核
        if only_4d and tensor.ndim != 4:
            continue

        weights = tensor.detach().cpu().numpy().ravel()
        layer_name = name.replace('.weight', '')
        layer_weights.append((layer_name, weights))

    return layer_weights

def plot_weight_distributions(
    layer_weights,
    max_plots=6,
    cols=3,
    bins=50,
    figsize=(16, 9),
    save_path='model_weights_visualization.png'
):
    """
    画权重分布图
    """
    if len(layer_weights) == 0:
        print("没有找到可视化的卷积层权重。")
        return

    layer_weights = layer_weights[:max_plots]
    n = len(layer_weights)
    rows = math.ceil(n / cols)

    sns.set_style("whitegrid")
    fig, axes = plt.subplots(rows, cols, figsize=figsize)
    if not isinstance(axes, np.ndarray):
        axes = np.array([axes])
    axes = axes.flatten()

    for i, (layer_name, weights) in enumerate(layer_weights):
        ax = axes[i]
        sns.histplot(
            weights,
            bins=bins,
            kde=True,
            stat='count',
            color='royalblue',
            edgecolor='black',
            alpha=0.4,
            ax=ax
        )
        ax.set_title(f'Layer: {layer_name}', fontsize=12)
        ax.set_xlabel('Weight Value', fontsize=10)
        ax.set_ylabel('Count', fontsize=10)

    # 删除多余子图
    for j in range(n, len(axes)):
        fig.delaxes(axes[j])

    fig.suptitle(
        'Model Weights Visualization\n'
        f'Source: {MODEL_PATH}',
        fontsize=18,
        y=0.98
    )
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()

    print(f'可视化结果已保存到: {os.path.abspath(save_path)}')

if __name__ == '__main__':
    state_dict = load_checkpoint_weights(MODEL_PATH)
    print(f'成功加载参数张量数: {len(state_dict)}')

    layer_weights = extract_conv_weights_from_state_dict(state_dict, only_4d=True)
    print(f'提取到卷积层权重数: {len(layer_weights)}')

    for name, w in layer_weights[:10]:
        print(f'{name}: {w.shape}')

    plot_weight_distributions(
        layer_weights=layer_weights,
        max_plots=6,
        cols=3,
        bins=50,
        figsize=(16, 9),
        save_path='u2netp_epoch100_weights.png'
    )