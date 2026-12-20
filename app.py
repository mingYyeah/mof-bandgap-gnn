"""交互网页：streamlit run app.py"""
import json

import numpy as np
import plotly.graph_objects as go
import streamlit as st
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

from mofgap.graph import read_any_cif
from mofgap.paths import ROOT
from mofgap.predictor import Predictor

BLUE, MUTED, AXIS = "#257de0", "#666666", "#c2c2c2"
MAX_ATOMS = 1000
EXAMPLES = {"ZIF-8（锌）": "ZIF-8", "ZIF-67（钴，骨架同 ZIF-8）": "ZIF-67", "MOF-5（锌）": "MOF-5"}
# Usual chemistry colours; every metal shares one colour and is named in the legend.
COLORS = {"H": "#c4c4c4", "C": "#7a7a7a", "N": "#3b6fd4", "O": "#d9423a", "F": "#6bbf59",
          "Cl": "#3fae49", "Br": "#a0522d", "I": "#7b3fa0", "S": "#e0b400", "P": "#f08a24"}
METAL, OTHER = "#8a5fd3", "#e08fb0"

st.set_page_config(page_title="MOF 带隙预测", page_icon="🔷", layout="wide")


@st.cache_resource(show_spinner="正在加载模型…")
def get_predictor():
    return Predictor()


@st.cache_data
def get_metrics():
    return json.loads((ROOT / "reports" / "metrics.json").read_text(encoding="utf-8"))


def familiar_cell(s):
    """The conventional cell shows the framework better than the primitive one."""
    try:
        cell = SpacegroupAnalyzer(s).get_conventional_standard_structure()
    except Exception:  # symmetry search fails on some distorted structures
        return s
    return cell if len(cell) <= MAX_ATOMS else s


def draw_structure(s):
    xyz = s.cart_coords
    radius = np.array([float(x.specie.atomic_radius or 1.5) for x in s])
    distance = np.linalg.norm(xyz[:, None] - xyz[None], axis=-1)
    i, j = np.where(np.triu(distance < 1.25 * (radius[:, None] + radius), 1) & (distance > 0.5))
    gap = np.full(len(i), None)
    lines = [np.stack([xyz[i, k], xyz[j, k], gap], 1).ravel() for k in range(3)]
    fig = go.Figure(go.Scatter3d(x=lines[0], y=lines[1], z=lines[2], mode="lines",
                                 line=dict(color=AXIS, width=4), hoverinfo="skip",
                                 showlegend=False))
    symbols = np.array([x.specie.symbol for x in s])
    for e in sorted(s.elements, key=lambda e: -e.Z):
        k = symbols == e.symbol
        fig.add_scatter3d(
            x=xyz[k, 0], y=xyz[k, 1], z=xyz[k, 2], mode="markers", name=e.symbol,
            marker=dict(size=8 if e.is_metal else 2.5 if e.symbol == "H" else 4,
                        color=METAL if e.is_metal else COLORS.get(e.symbol, OTHER),
                        line=dict(width=0)),
            hovertemplate=e.symbol + "<extra></extra>")
    a, b, c = s.lattice.matrix
    o = np.zeros(3)
    path = np.array([o, a, a + b, b, o, c, a + c, a + b + c, b + c, c, a + c, a, a + b,
                     a + b + c, b + c, b])
    fig.add_scatter3d(x=path[:, 0], y=path[:, 1], z=path[:, 2], mode="lines", hoverinfo="skip",
                      line=dict(color=MUTED, width=1.5), showlegend=False)
    hidden = dict(visible=False)
    fig.update_layout(height=430, margin=dict(l=0, r=0, t=0, b=0),
                      scene=dict(xaxis=hidden, yaxis=hidden, zaxis=hidden, aspectmode="data",
                                 camera=dict(eye=dict(x=1.55, y=0.3, z=0.2))),
                      legend=dict(orientation="h", y=0, itemsizing="constant"))
    return fig


def draw_position(hist, gap):
    left = np.array(hist["left"])
    fig = go.Figure(go.Bar(
        x=left + hist["width"] / 2, y=hist["count"], marker_color=BLUE, width=hist["width"] * 0.9,
        customdata=np.stack([left, left + hist["width"]], 1),
        hovertemplate="%{customdata[0]:.2f}–%{customdata[1]:.2f} eV：%{y} 个<extra></extra>"))
    fig.add_vline(x=gap, line=dict(color=MUTED, width=2, dash="6px,4px"))
    fig.add_annotation(x=gap, y=1, yref="paper", text="本结构", showarrow=False,
                       xanchor="left", xshift=5, font_color=MUTED)
    fig.update_layout(height=250, margin=dict(l=10, r=10, t=10, b=10), showlegend=False)
    fig.update_xaxes(title="DFT 带隙 (eV)", showgrid=False, range=[0, 7])
    fig.update_yaxes(title="训练集中的 MOF 数量")
    return fig


metrics = get_metrics()
data, best, raw = metrics["data"], metrics["ensemble"], metrics["unrelaxed_input"]

st.title("MOF 晶体结构 → 带隙")
st.caption(f"图神经网络，用 {data['train']:,} 个 MOF 的 DFT 计算结果训练。"
           "上传一个 CIF 文件，几秒内给出带隙估计。")

with st.sidebar:
    st.header("输入结构")
    upload = st.file_uploader("上传 CIF 文件", type="cif")
    example = st.selectbox("或选择示例", EXAMPLES, disabled=upload is not None)
    relaxed = st.checkbox("结构已经过 DFT 优化", help="训练数据都是 DFT 优化后的结构。"
                          "直接来自实验或手工搭建的结构误差更大，误差范围会相应放宽。")

tab_predict, tab_model, tab_about = st.tabs(["预测", "模型表现", "数据与局限"])

with tab_predict:
    if upload is not None:
        name = upload.name
        text = upload.getvalue().decode("utf-8", errors="replace")
    else:
        name = EXAMPLES[example]
        text = (ROOT / "examples" / f"{name}.cif").read_text(encoding="utf-8")
    structure = None
    try:
        structure = read_any_cif(text)
    except Exception as error:  # pymatgen raises many kinds of errors on broken files
        if "disordered" in str(error):
            st.error("这个结构含有无序原子（占有率小于 1）。请先处理成有序结构再上传。")
        else:
            st.error("无法读取这个 CIF 文件，请检查文件是否完整。")
    if structure is not None and len(structure) > MAX_ATOMS:
        st.error(f"原胞有 {len(structure)} 个原子，超过上限 {MAX_ATOMS}。")
        structure = None
    if structure is not None:
        result = get_predictor().predict(structure, relaxed)
        symbols = {e.symbol for e in structure.elements}
        a, b, c = st.columns(3)
        a.metric("预测带隙（PBE）", f"{result.gap:.2f} eV")
        a.caption(f"80% 误差范围：{result.low:.2f} – {result.high:.2f} eV")
        b.metric("化学式", structure.composition.reduced_composition.hill_formula.replace(" ", ""))
        b.caption(name)
        c.metric("原胞原子数", len(structure))
        c.caption(f"密度 {structure.density:.2f} g/cm³")
        if not any(e.is_metal for e in structure.elements) or "C" not in symbols:
            st.warning("这个结构不含金属或不含碳，看起来不是 MOF，预测不可靠。", icon="⚠️")
        elif "H" not in symbols:
            st.warning("结构中没有氢原子。实验 CIF 常常缺氢，请确认是否需要补上，"
                       "否则预测会偏离。", icon="⚠️")
        if result.rare_elements:
            rare = "、".join(f"{k}（{n} 个）" for k, n in result.rare_elements.items())
            st.warning(f"训练集中含这些元素的 MOF 很少：{rare}。预测不可靠。", icon="⚠️")
        left, right = st.columns([3, 2])
        left.subheader("晶体结构")
        left.plotly_chart(draw_structure(familiar_cell(structure)), width="stretch")
        right.subheader("在训练集中的位置")
        right.plotly_chart(draw_position(metrics["training_gap_histogram"], result.gap),
                           width="stretch")
        right.caption(f"PBE 会系统性低估带隙。同一数据库中更精确的 HSE06 计算平均高出 "
                      f"{metrics['hse06_minus_pbe']['mean']:.1f} eV，所以请用它比较不同 MOF，"
                      "不要直接和实验值对照。")
        if upload is None:
            st.caption("示例结构由本项目按晶体对称性和标准键长搭建。"
                       "训练集中有同样的材料，所以示例不能用来检验精度。")

with tab_model:
    st.markdown(f"以下成绩来自 {data['test']:,} 个训练时没有用过的 MOF。")
    a, b, c = st.columns(3)
    a.metric("图神经网络平均误差", f"{best['mae']:.2f} eV")
    a.caption(f"R² = {best['r2']:.2f}")
    b.metric("随机森林平均误差", f"{metrics['random_forest']['mae']:.2f} eV")
    b.caption("只用化学成分和密度")
    c.metric("只猜中位数", f"{metrics['mae_by_run']['random']['constant']:.2f} eV")
    c.caption("不看结构的基线")
    figures = ROOT / "reports" / "figures"
    left, right = st.columns([2, 3])
    left.image(figures / "learning_curve.png")
    right.image(figures / "parity.png")

with tab_about:
    st.markdown(f"""
**数据**　[QMOF 数据库](https://doi.org/10.6084/m9.figshare.13147324)，
{data['crystals']:,} 个 MOF 及其 DFT（PBE）带隙。

**局限**
- **预测的是 PBE 计算值，不是实验值。** PBE 系统性低估带隙。
- **未优化的结构误差更大。** 测试集中有 {raw['all']['n']} 个 MOF 附有优化前的结构，用它们作输入时，
  平均误差从 {raw['all']['mae_relaxed']:.2f} 升到 {raw['all']['mae_unrelaxed']:.2f} eV。其中
  {raw['experimental_CoRE']['n']} 个来自实验整理数据库，误差为
  {raw['experimental_CoRE']['mae_unrelaxed']:.2f} eV。
- **接近零的带隙会被高估。** 带隙低于 0.5 eV 的 MOF 平均误差为
  {metrics['error_by_gap'][0]['mae']:.2f} eV，不能用来判断材料是否为金属。
- 残留溶剂、缺失的氢原子和无序原子都会影响结果，上传前请先清理结构。
""")
