#!/usr/bin/env python3
"""简单的 WandB 登录测试脚本"""

import wandb

try:
    # 尝试初始化 wandb（会触发登录）
    wandb.login()
    print("✅ WandB 登录成功!")
    print(f"当前用户: {wandb.api.viewer()}")
except Exception as e:
    print(f"❌ WandB 登录失败: {e}")
    print("请运行 'wandb login' 进行首次登录设置")
