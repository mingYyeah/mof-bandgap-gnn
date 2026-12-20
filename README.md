# MOF 晶体结构 → 带隙（图神经网络）

上传一个 MOF 的晶体结构文件（CIF），几秒内估计它的带隙，省去耗时的 DFT 计算。模型是用 PyTorch 写的图神经网络，附带交互网页。

*A crystal graph neural network that predicts DFT band gaps of metal-organic frameworks, trained on 16,297 structures from the QMOF database. Test error: 0.20 eV.*

![网页截图](reports/figures/app.png)

## 结果

测试集是 2,038 个训练时没有用过的 MOF，目标值是 PBE 带隙。

| 模型 | 平均误差 | R² |
|---|---|---|
| 只猜中位数 | 0.91 eV | – |
| 随机森林（化学成分 + 密度） | 0.43 eV | 0.72 |
| 图神经网络，单个 | 0.21 eV | – |
| **图神经网络，3 个取平均** | **0.20 eV**（95% 区间 0.19 – 0.21） | **0.93** |

![预测值与 DFT 值对比](reports/figures/parity.png)

作为参照，QMOF 官方基准中同类模型（CGCNN）的误差是 [0.27 eV](https://github.com/Andrew-S-Rosen/QMOF/blob/main/benchmarks.md)。两边的数据版本和划分不同，只能粗略比较。

## 三个发现

**1. 数据越多，深度学习的优势越大。** 只有 200 个 MOF 时，图神经网络的误差只比随机森林低 9%；用 16,297 个时低 51%。每个点是一次独立训练，共用同一个测试集。

<img src="reports/figures/learning_curve.png" width="560">

这里比较的是两套完整方案，而不只是算法：图神经网络能看到原子怎样连接，随机森林只看到成分和密度。

**2. 换成没见过的化学式，误差上升约 13%。** 随机划分时，16% 的测试 MOF 在训练集中有相同化学式的“近亲”。让同一化学式只出现在一边之后，单个模型的误差从 0.21 升到 0.24 eV，仍明显好于随机森林的 0.47 eV。

**3. 直接用实验结构，误差接近翻倍。** 训练数据都是 DFT 优化后的结构，而用户手里的 CIF 通常不是。我用测试集中附有优化前结构的 MOF 检验了这一点：

| 输入结构的来源 | 数量 | 优化后的结构 | 优化前的结构 |
|---|---|---|---|
| 全部（多数为假想结构） | 416 | 0.19 eV | 0.29 eV |
| 其中来自实验整理数据库 CoRE | 75 | 0.23 eV | 0.40 eV |

因此网页默认把输入当作未优化结构，并给出更宽的误差范围。标称 80% 的范围在这 416 个 MOF 上实际覆盖 81%。

## 运行网页

模型已包含在仓库里，不需要下载数据，也不需要显卡。

```bash
pip install -r requirements.txt
streamlit run app.py
```

内置 ZIF-8、ZIF-67 和 MOF-5 三个示例。ZIF-8 与 ZIF-67 骨架相同，只是锌换成了钴，预测带隙却从 4.4 eV 降到 1.2 eV（DFT 值为 4.4 和 1.1 eV）。这三种材料都在训练集中，只用来演示，不能证明精度。

## 重新训练

```bash
python -m scripts.prepare     # 下载 QMOF（392 MB）并转换成图
python -m scripts.run_all     # 训练全部模型，RTX 4060 笔记本约 2 小时，可中断续跑
python -m scripts.evaluate    # 计算指标，打包模型
python -m scripts.figures     # 画图
pytest                        # 测试
```

数据默认放在 `data/`。要放到别处，把路径写进 `data_dir.txt`，或设置环境变量 `MOFGAP_DATA`。使用 NVIDIA 显卡时，先按 [PyTorch 官网](https://pytorch.org/get-started/locally/)安装 CUDA 版本。

## 模型

参照 CGCNN（[Xie & Grossman, 2018](https://doi.org/10.1103/PhysRevLett.120.145301)）自行实现：

- **图**：每个原子是一个节点，与 8 Å 内最近的 12 个原子相连，边上记录距离。
- **网络**：4 层图卷积，宽度 128；对所有原子取平均值和最大值，合起来输出带隙。
- **避免泄漏**：QMOF 的 CIF 里带有 DFT 算出的电荷和自旋，它们与带隙出自同一次计算，所以只读取元素和坐标。
- **误差范围**：3 个模型分歧越大，范围越宽；宽度由验证集的实际误差决定。

## 局限

- **预测的是 PBE 计算值，不是实验值。** PBE 系统性低估带隙：同一数据库中，更精确的 HSE06 计算平均高 1.5 eV。适合比较和初筛 MOF，不适合直接对照实验。
- **偶尔会错得很远。** 约 1% 的测试 MOF 误差超过 1 eV，而且误差范围不一定能提示出来。
- **不能判断材料是否为金属。** 带隙低于 0.5 eV 时容易高估，平均误差 0.30 eV。
- **结构要干净。** 残留溶剂、缺失的氢原子会影响结果；无序结构不能直接使用。
- **没有系统调参。** 两种模型都用了一组常见设置，各自都还有提升空间。“没见过的化学式”只训练了一次。
- 这是学习和展示项目，方法本身不是新的。

## 项目结构

```
app.py               交互网页
mofgap/graph.py      晶体结构 → 图
mofgap/model.py      图神经网络
mofgap/predictor.py  最终模型与误差范围
scripts/             数据准备、训练、评估、画图
models/ensemble.pt   训练好的模型（4 MB）
examples/            示例结构
reports/             指标与图表
tests/               测试
```

## 数据来源与许可

训练数据来自 [QMOF 数据库](https://doi.org/10.6084/m9.figshare.13147324) v18。它的下载页没有写明许可，因此本仓库不包含其中的数据，只提供下载脚本。使用时请引用原作者的论文：

- Rosen et al., *Matter* 2021, [10.1016/j.matt.2021.02.015](https://doi.org/10.1016/j.matt.2021.02.015)
- Rosen et al., *npj Comput. Mater.* 2022, [10.1038/s41524-022-00796-6](https://doi.org/10.1038/s41524-022-00796-6)

`examples/` 中的结构由 [`scripts/examples.py`](scripts/examples.py) 按晶体对称性和标准键长搭建，不取自 QMOF。

代码使用 [MIT 许可](LICENSE)。
