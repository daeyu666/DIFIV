# M6.1 · 异时相 HSI–MSI 融合的双向收益回归

本目录提供单时相训练对构造、冻结候选接口、收益监督、三组特征消融与物理约束求解。它是已有融合模型的第二阶段。使用者需要接入本地冻结的 M5.2 / M6.0 候选生成函数，或使用已导出的候选。仓库中未包含其他阶段的模型权重、训练数据、实测场景和私有脚本。

## 1. 环境与自检

在 M61 目录运行。建议 Python 3.11/3.12 和适合本机 CUDA 的 PyTorch。物理运算使用 NumPy/SciPy 双精度，网络可使用 CPU 或 GPU。若 CPU 多线程调度过慢，可设置 OPENBLAS_NUM_THREADS=1 和 MKL_NUM_THREADS=1。

```bash
python -m pip install -r requirements.txt
python test_m61.py
```

自检使用合成影像和极小的测试替身。它检查相位、局部 Gram 矩阵、伴随标签、三角形约束、退化块、投影梯度、误差展开、三种特征配置的训练与去真值推理。禁止将测试替身用于正式实验。

## 2. 在服务器接入现有模型

在本地新建 server_bridge.py，提供 build(yh, ym, R) 函数。输入是三个 NumPy 数组，返回值为下表中的冻结输出字典。函数内部复用 M6.0 构造候选的实际代码，保留原有定标、滤波和噪声估计，模型在首次调用时初始化、切换到 eval 并缓存。调用端只传观测和光谱响应。不要从文件名、GT、变化标签或 Oracle 读取任何门控特征。

| 字段 | 维度 | 说明 |
|---|---|---|
| YH、YM、R | L×h×w、M×H×W、M×L | 输入。H=4h，W=4w，R 在当前 YH/YM 的辐射单位下有效 |
| E | L×r | 与 D、F 一致的目标正交光谱基 |
| D、F | r×H×W | 最终零空间投影前的参考细节和恢复细节，未乘 C0 |
| C0 | H×W | 实际使用的 G5_p3，值为 1 表示偏向先验 |
| Xdc | L×H×W | 公共底图，含 LowMix 和 B_est SubDC，尚未注入 D/F |
| G2、G3、G4 | h×w 或 H×W | 单张原始观测证据图，移除 batch 和单通道轴 |
| X0_check | L×H×W | 已有 M6.0 基线的独立输出。audit 必需，eval 可选 |

示意接口如下。将 frozen_v1 替换为服务器已有的函数。若训练调用只能处理 Tensor，在该函数内完成 NumPy 与 Tensor 的转换。脚本模块请使用独立名称，避免与本目录的 run、risk、physics 重名。

```python
def build(yh, ym, R):
    out = frozen_v1(yh, ym, R)  # 接入已有实现，禁止用测试替身
    names = ("E", "D", "F", "C0", "Xdc", "G2", "G3", "G4", "X0_check")
    return {k: out[k] for k in names}
```

也可用已有 M6.0 输出直接创建每景一个 NPZ，字段为表中所有输入与输出，离线评分附加 GT[L,H,W]。此时 audit 与 eval 省略 --adapter。只传原始观测时必须指定 --adapter server_bridge:build。相同接口也用于训练样本的冻结候选生成。

```bash
python audit.py --adapter server_bridge:build --cases data/dev/*.npz --out runs/audit
```

audit 为离线诊断，读取 GT 核查真实收益，不能进入盲推理或训练选模。先确认 X0_check 与重构的 X0 最大差值不超过 1e-5。核对每景 G5 分数和双向正收益比例。代码按未归一化的平方和定义 b 和 h，PSNR_band 使用各 GT 波段最大值，若原评价脚本口径不同请对同一输出用原脚本复算。PGD 使用安全谱上界，步长可能与旧脚本不同。

## 3. 训练样本与缓存

准备独立的单时相开发训练场景和验证场景，每个 NPZ 包含 HSI[L,H,W] 以及 R[M,L]。按 M3 的训练习惯预先归一化并配套有效 R。缓存器不会做二次归一化。不要把正式异时相测试区用于训练、拟合参数或选模。manifest.json 示例见下，路径相对执行目录。

```json
{
  "train": [
    {"group":"scene_A", "npz":"data/train_A.npz"},
    {"group":"scene_B", "npz":"data/train_B.npz"}
  ],
  "val": [{"group":"scene_C", "npz":"data/valid_C.npz"}]
}
```

同一地理区域和同源裁片使用同一 group。代码会拒绝跨训练与验证的重复组或完全相同影像，不能自动发现部分重叠。试跑可先用 16 和 8 个样本检查接口，再用新目录缓存完整开发数据。

```bash
python run.py cache --manifest manifest.json --adapter server_bridge:build \
  --train-count 1024 --val-count 128 --patch 80 --snr 35 --seed 42 --out runs/cache42
```

每种扰动轮换采样，含同时间、辐射、波段缩放、纹理、地物替换、模糊、平移与混合。只扰动参考，目标 LR-HSI 保持原时相。合成的局部掩膜由平滑随机场和亮度引导产生。扰动类型仅写入缓存作统计，训练特征不会读取。它们是受控训练样本，跨真实时相的泛化需要另行评估。

## 4. 训练及盲推理

```bash
python run.py train --cache runs/cache42 --mode all --steps 3000 --batch 16 --out runs/all42
python run.py train --cache runs/cache42 --mode obs --steps 3000 --batch 16 --out runs/obs42
python run.py train --cache runs/cache42 --mode detail --steps 3000 --batch 16 --out runs/detail42
python run.py eval --weights runs/all42/best.pt --adapter server_bridge:build \
  --cases data/dev/*.npz --steps 3 --out runs/pred42
```

默认 eval 不读取 GT。需要离线指标时加入 --score 并使用新的输出目录。输出每景 NPZ 含 X0、X、C、a、b_hat、delta_lr_max，metrics.csv 记录门控统计与低分泄漏。用 --steps 0 仅运行 2×2 初始化。--guard 和 --damping 默认关闭，前者在 C0 全图均值小于所给阈值时退回基线，后者加对角阻尼。若启用，必须使用独立验证集确定参数并单独报告。

本轮只训练收益预测头。all 使用 12 个观测特征和 17 个候选特征，含局部与场景上下文，68,130 个参数。obs 和 detail 各取一组特征，求解器仍使用共同的候选方向和物理代价。特征标准化只拟合训练集，按验证集收益回归损失选择 best.pt。检查 log.csv 中 val 相对 val_zero（不修正）的变化。模型选定后再评估真实场景，报告各景相对冻结基线的增益、最差同时相退化、SAM、原协议梯度误差及求解开销。

## 5. 数学约定

- Z = F − D。X0 = Xdc + E N(D + C0 Z)。N 沿用 8×8、σ=4 的周期高斯算子，4 倍抽取，起始相位为 (2,2)，网格中心从 2.5 开始。
- 第 j 个节点有两个方向 E N[B_j (1−C0) Z] 与 −E N[B_j C0 Z]。b 是由方向与 GT−X0 求内积得到的匹配项，h 是各方向平方范数。只监督 b 的归一化形式，不监督可能非唯一的最优双向权重。
- 令 s 为各节点两方向 h 之和的均值并设数值下限。训练目标为 b / sqrt((h + 1e−8 s) s)，权重为 min(4, sqrt(h/s))，损失为加权 Smooth L1。推理时按原单位反变换。该标度用于减轻直接回归 b/h 的长尾风险，没有假定收益估计无偏。
- 每个 2×2 块精确枚举三角形内点与各条边的最优点。随后使用完整耦合算子执行三步投影梯度，保持每对系数非负且和不超过 1。输出 C = C0 + (1−C0) B a_plus − C0 B a_minus，再用 E N[(C−C0) Z] 修正 X0。
- 真实 b 下的求解器恢复率属于离线诊断。预测 b 可能给出错误方向，零空间约束只保证对给定 P 的低分预测不变，不能保证真实重建误差下降。
