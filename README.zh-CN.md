# 晶圆图缺陷模式分类（WM-811K 协议）

<p align="center">
  <a href="./README.md">English</a> · <b>简体中文</b>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/dataset-WM--811K%20protocol-1f6feb" alt="dataset">
  <img src="https://img.shields.io/badge/classes-9-c8553d" alt="classes">
  <img src="https://img.shields.io/badge/macro%20F1-0.947-4a8c5c" alt="score">
  <img src="https://img.shields.io/badge/license-MIT-8a8f96" alt="license">
</p>

九类晶圆图失效模式识别：手工描述符与轻量 CNN 的对比，
外加在「单一类别占 79 %」的分布下、对四种类别不平衡策略的受控比较。

---

## 目录

- [为什么做这个](#为什么做这个)
- [做了什么](#做了什么)
- [安装](#安装)
- [快速开始](#快速开始)
- [结果](#结果)
- [仓库结构](#仓库结构)
- [局限](#局限)
- [参与贡献](#参与贡献)
- [许可证](#许可证)

---

## 为什么做这个

晶圆图分类的论文都在报准确率。但当 `none` 占 WM-811K 有标注晶圆的 97.9 % 时，
准确率是最不该当头条的数字：一个无条件预测 `none` 的模型能拿 97.9 %，
而它什么都没学到。

这个仓库把**宏 F1 与逐类召回**和准确率并列报告，
然后做了真正重要的那个实验：同一个 CNN、同一份数据、同样的 epoch 数，
在四种不平衡处理下各跑一遍。
**普通交叉熵与均衡重采样之间的差距，才是结论本身。**

还有一点更微妙：这里的数据是**合成**的，而要让它「难到有意义」需要刻意设计。
确定性的几何生成器产出的图，随机森林能拿 100 %——那等于什么都没测。
所以生成器在几何之上叠了四种独立的噪声源，
最终 0.947 的宏 F1 与真实数据集上已发表的结果处在同一区间。

## 做了什么

- **schema 兼容的合成数据**：同样的九个类别、同样的 0/1/2 图编码、
  同样的列结构（`waferMap`、`dieSize`、`lotName`、`waferIndex`、
  `trainTestLabel`）。把真实的 `LSWMD.pkl` 放进 `data/raw/`，
  整条流水线无需改代码即可切换。
- **43 个手工描述符**：径向与角向失效分布、质心偏移、对称性、
  连通域统计、行列占用率。
- **三个经典基线**：多数类、随机森林、RBF-SVM。
- **一个轻量 3 通道 CNN**：40×40 输入、约 12 万参数，笔记本 CPU 上几分钟训完。
- **四种不平衡策略**在完全相同的条件下对比：
  普通交叉熵、类别加权、均衡重采样、focal loss。
- **9 张图**，含混淆矩阵与逐类 F1 对比。

## 安装

```bash
git clone https://github.com/ilo-love7/wafer-defect-classification.git
cd wafer-defect-classification
python -m venv .venv && . .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

`torch` 只有 CNN 需要；经典基线不装也能跑。

## 快速开始

```bash
python src/run_all.py
```

预期输出（笔记本 CPU 上约 5 分钟）：

```
dataset: 13939 wafers  [synthetic surrogate]

=== S2 summary ===
majority       acc=0.8278  macroF1=0.1006
random_forest  acc=0.9684  macroF1=0.9468
svm_rbf        acc=0.9345  macroF1=0.9251
cnn            acc=0.9823  macroF1=0.9350
imbalance strategies:
  plain_ce          acc=0.9555 F1=0.7771 minorityRecall=0.744
  class_weight      acc=0.9321 F1=0.8691 minorityRecall=0.917
  balanced_resample acc=0.9450 F1=0.9094 minorityRecall=0.958
  focal_loss        acc=0.9684 F1=0.8641 minorityRecall=0.822
```

## 结果

### 类别分布

| 类别 | 晶圆数 | 占比 |
|---|---|---|
| Center | 300 | 2.15 % |
| Donut | 300 | 2.15 % |
| Edge-Loc | 300 | 2.15 % |
| Edge-Ring | 300 | 2.15 % |
| Loc | 300 | 2.15 % |
| Near-full | 300 | 2.15 % |
| Random | 300 | 2.15 % |
| Scratch | 300 | 2.15 % |
| none | 11 539 | 82.78 % |
| **合计** | **13 939** | 100 % |

### 模型对比

| 模型 | 准确率 | 宏 F1 | 加权 F1 |
|---|---|---|---|
| 多数类（恒预测 `none`） | 0.8278 | 0.1006 | 0.7499 |
| 随机森林（43 描述符） | 0.9684 | **0.9468** | 0.9741 |
| SVM-RBF（43 描述符） | 0.9345 | 0.9251 | 0.9525 |
| CNN（40×40×3） | **0.9823** | 0.9350 | 0.9816 |

CNN 在准确率和加权 F1 上赢，但在**宏 F1 上输给随机森林**——
它对主导类更强、对稀有类更弱。这个反转正是准确率所掩盖的东西。

### 逐类性能

| 类别 | 支持数 | RF F1 | CNN F1 |
|---|---|---|---|
| Center | 45 | 1.000 | 0.915 |
| Donut | 45 | 1.000 | 0.978 |
| Edge-Loc | 45 | 1.000 | 0.953 |
| Edge-Ring | 45 | 1.000 | 0.968 |
| Loc | 45 | 0.989 | 0.902 |
| Near-full | 45 | 1.000 | 1.000 |
| **Random** | 45 | **0.552** | **0.716** |
| Scratch | 45 | 1.000 | 0.989 |
| none | 1731 | 0.981 | 0.993 |

`Random` 是唯一两个模型都吃力的类别，而且这是刻意设计的：
随机失效图在统计上与背景噪声底相似，因此它是任务真正变得歧义的那一类。
两个模型都落在 0.55–0.72 F1 区间，这正是生成器想要制造出来的不可约误差。

### 类别不平衡策略

同一架构、同一 5 000 张子集、各训练 6 个 epoch：

| 策略 | 准确率 | 宏 F1 | 少数类召回 |
|---|---|---|---|
| 普通交叉熵 | 0.9555 | 0.7771 | 0.744 |
| 类别加权 | 0.9321 | 0.8691 | 0.917 |
| 均衡重采样 | 0.9450 | **0.9094** | **0.958** |
| focal loss（γ = 2） | **0.9684** | 0.8641 | 0.822 |

普通交叉熵拿到了第二高的准确率，却是**最差**的宏 F1：
它靠无视稀有类来换准确率。均衡重采样让出 1.05 个百分点的准确率，
换来 **宏 F1 +13.2 个百分点、少数类召回 +21.4 个百分点**——
这是任何一座晶圆厂都会做的交换，因为漏掉一个 `Scratch` 特征意味着一整批报废。

focal loss 在这里不如重采样。这是真实结果，不是 bug：
在 5 000 样本上只训 6 个 epoch 时，focal 项主要在压低简单样本的权重，
却没有给稀有类足够的重复曝光去学习。

### 最有信息量的描述符

| 特征 | 重要性 |
|---|---|
| `fail_radius_mean` | 0.0753 |
| `density_edge` | 0.0626 |
| `radial_weighted_mean` | 0.0624 |
| `centroid_dist` | 0.0563 |
| `fail_ratio` | 0.0509 |
| `density_middle` | 0.0478 |

前六名全是关于失效**在哪里**，而不是**有多少**——
这与「类别由空间模式而非良率定义」这一事实一致。

### 图

| | |
|---|---|
| ![每类一个样例](./figures/fig02_examples.png) | ![类别分布](./figures/fig01_class_distribution.png) |
| 每个失效类别的一张合成晶圆图 | 类别分布：79 % 的 `none` 问题 |
| ![随机森林混淆矩阵](./figures/fig04_confusion_rf.png) | ![CNN 混淆矩阵](./figures/fig06_confusion_cnn.png) |
| 随机森林混淆矩阵 | CNN 混淆矩阵 |

完整 9 张图见 [`figures/`](./figures)。

## 仓库结构

```
src/
  wafer_synth.py     schema 兼容生成器，含四种噪声源
  data.py            WM-811K 加载器 + 合成兜底，固定网格重采样
  features.py        43 个手工描述符
  models.py          多数类 / RF / SVM 基线，WaferCNN，focal loss
  run_all.py         EDA、模型对比、不平衡扫描、9 张图、报告
figures/             生成的 .png 文件
reports/             report.md 与 results.json
```

## 局限

- **数据是合成的。** 无论加多少噪声，九个模式终究来自显式几何原语，
  而不是真实工艺异常。这里的绝对分数不能与完整 WM-811K 上的分数直接比较。
- **类别分布比已发表的更均衡。** 按比例采样会让 12 000 张里只有 10 张 `Donut`
  和 3 张 `Near-full`，没有分类器能从中学习。每类 300 的下限是建模决策；
  在 `wafer_synth.generate` 里设 `min_per_class=0` 可恢复严格比例。
- **没有数据增强。** 已发表的 CNN 基线用了旋转、翻转、mixup 和更大的网络。
  这里刻意做小，好让整个研究在 CPU 上约五分钟跑完。
- **不平衡扫描只训 6 个 epoch**，所以四种策略是在固定算力预算下比较的，
  不是在收敛点比较。训更久大概率会缩小 focal loss 与重采样的差距。
- **`Random` 与 `none` 是硬边界**，主导了误差。生产系统应当为这一对
  单独配一个异常检测器，而不是用九分类器硬扛。

## 参与贡献

欢迎提 issue 和 PR。两条规矩：

1. **必须报宏 F1，不能只报准确率。** 多数类基线准确率 0.83，宏 F1 只有 0.10。
2. **改了生成器就要全部重跑。** 噪声水平决定难度，也就决定了本 README 里的每个数字。

## 许可证

MIT，见 [LICENSE](./LICENSE)。
