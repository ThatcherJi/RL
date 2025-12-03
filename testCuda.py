import torch
print(torch.__version__)            # 检查 PyTorch 版本
print(torch.cuda.is_available())    # 检查 CUDA 是否可用 (应返回 True)
print(torch.cuda.get_device_name(0)) # 检查是否能识别显卡名称 (应显示 RTX 4060)