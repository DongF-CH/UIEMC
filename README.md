本项目实现了一种水下图像增强网络，融合了DICAM和Shallow-UWnet深度网络结构，通过多尺度卷积、通道注意力与级联结构提升水下图像清晰度、对比度与细节表现。

✨ 特点 
- ✔️ 引入 DICAM 对 RGB 三通道分别进行特征提取与注意力增强  
- ✔️ 采用 Inception-like Inc 模块，实现不同感受野特征融合  
- ✔️ CAM 注意力机制提升显著区域恢复能力  
- ✔️ Shallow-UWnet结构结合多卷积与Skip Connection  
- ✔️ 支持 PyTorch   
- ✔️ 适用于UIQM、PSNR、SSIM 评估  

📦 环境要求
推荐 Python 3.7+

目录结构

├── data/

│ ├── input/ # 水下图像

│ ├── label/ # 对应清晰图像

│ ├── output/ # 预测结果保存
