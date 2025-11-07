# 抬腕即安: **基于抬腕动作的智能腕带设备身份认证**

该项目实现了一种基于智能手表的用户认证深度学习模型，该模型利用抬腕动作信号，采用时域和频域特征融合提取的建模方式。

---

## 🔹 1. 项目介绍

本仓库主要包含：

- ✅ 数据预处理与增强流程  
- ✅ WristPrintNet 模型实现  
- ✅ 训练与评估脚本  
- ✅ 可配置的训练参数  
- ✅ 支持变长时序信号建模

---

## 🔹 2. 环境配置

```bash
# 1.创建虚拟环境
conda create -n tffusion python=3.12
conda activate tffusion

# 2. 安装依赖
pip install -r requirements.txt
```