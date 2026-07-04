from __future__ import annotations

from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st


ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "sample_consumer_research.xlsx"
REQUIRED_SHEETS = {"respondents", "survey", "touchpoints", "codebook"}


st.set_page_config(
    page_title="消费者调研定量分析工具",
    page_icon="📈",
    layout="wide",
)


def pct_text(value: float) -> str:
    return f"{value:.1%}"


def nps_group(score: int) -> str:
    if score >= 9:
        return "推荐者"
    if score >= 7:
        return "中立者"
    return "贬损者"


def read_workbook(file) -> dict[str, pd.DataFrame]:
    workbook = pd.ExcelFile(file)
    sheet_map = {name.lower(): name for name in workbook.sheet_names}
    missing = sorted(REQUIRED_SHEETS - set(sheet_map))
    if missing:
        raise ValueError(f"缺少工作表：{', '.join(missing)}")

    data = {sheet: pd.read_excel(workbook, sheet_name=sheet_map[sheet]) for sheet in REQUIRED_SHEETS}
    data["survey"]["nps_group"] = data["survey"]["nps_score"].map(nps_group)
    return data


@st.cache_data
def load_repo_data() -> dict[str, pd.DataFrame]:
    return read_workbook(DATA_PATH)


def merge_data(data: dict[str, pd.DataFrame]) -> pd.DataFrame:
    return data["respondents"].merge(data["survey"], on="respondent_id", how="inner")


def nps_value(df: pd.DataFrame) -> float:
    promoters = (df["nps_score"] >= 9).mean()
    detractors = (df["nps_score"] <= 6).mean()
    return promoters - detractors


def cross_tab_rate(df: pd.DataFrame, row_field: str, metric: str) -> pd.DataFrame:
    result = (
        df.groupby(row_field, as_index=False)
        .agg(sample_size=("respondent_id", "nunique"), rate=(metric, "mean"))
        .sort_values("rate", ascending=False)
    )
    return result


def build_research_summary(df: pd.DataFrame, touchpoints: pd.DataFrame) -> list[str]:
    awareness = df["brand_awareness"].mean()
    consideration = df["brand_consideration"].mean()
    purchase = df["purchase_3m"].mean()
    repurchase = df["repurchase_intent"].mean()
    nps = nps_value(df)
    satisfaction = df["satisfaction_score"].mean()

    best_segment = (
        df.groupby("member_level", as_index=False)
        .agg(purchase_rate=("purchase_3m", "mean"), sample_size=("respondent_id", "nunique"))
        .sort_values("purchase_rate", ascending=False)
        .iloc[0]
    )
    top_touchpoint = (
        touchpoints.merge(df[["respondent_id"]], on="respondent_id", how="inner")
        .groupby("touchpoint", as_index=False)
        .agg(users=("respondent_id", "nunique"))
        .sort_values("users", ascending=False)
        .iloc[0]
    )

    summary = [
        f"品牌漏斗：当前样本品牌认知率为 {pct_text(awareness)}，考虑率为 {pct_text(consideration)}，近3个月购买率为 {pct_text(purchase)}，复购意向为 {pct_text(repurchase)}。",
        f"NPS与满意度：NPS为 {nps * 100:.1f}，平均满意度为 {satisfaction:.1f}/10，需要结合贬损者占比进一步拆解服务、价格和履约体验。",
        f"人群洞察：{best_segment['member_level']} 的购买率最高，达到 {pct_text(best_segment['purchase_rate'])}，可作为后续精细化运营重点人群。",
        f"触点洞察：当前覆盖人数最高的接触渠道是 {top_touchpoint['touchpoint']}，建议结合购买转化率判断渠道质量，而不是只看曝光规模。",
    ]
    if purchase < consideration * 0.65:
        summary.append("转化风险：从考虑到购买存在明显流失，建议重点排查价格感知、商品卖点、购买便利性和促销资源。")
    if nps < 0.1:
        summary.append("口碑风险：NPS偏弱，建议对贬损者样本做原因追问或文本归因，识别影响推荐意愿的核心痛点。")
    return summary


st.title("消费者调研定量分析工具")
st.caption("模拟市场研究公司定量分析场景：问卷数据清洗、交叉分析、品牌漏斗、NPS、触点分析和研究报告输出。")

with st.expander("Excel数据格式", expanded=False):
    st.markdown(
        """
固定读取 `data/sample_consumer_research.xlsx`，需要包含：

- `respondents`：受访者画像，如城市等级、性别、年龄、收入、会员等级
- `survey`：问卷回答，如品牌认知、购买考虑、近3个月购买、复购意向、满意度、NPS
- `touchpoints`：多选题拆分后的渠道触点长表
- `codebook`：字段含义和编码说明
        """
    )

uploaded = st.file_uploader("临时上传调研Excel", type=["xlsx"], help="用于临时测试，不会覆盖仓库固定数据。")
try:
    if uploaded is not None:
        data = read_workbook(uploaded)
        st.info(f"当前数据源：用户临时上传的调研数据（{uploaded.name}）")
    else:
        data = load_repo_data()
        st.info(f"当前数据源：仓库固定Excel `{DATA_PATH.name}`")
except Exception as exc:
    st.error(f"数据读取失败：{exc}")
    st.stop()

df = merge_data(data)
touchpoints = data["touchpoints"]

with st.sidebar:
    st.header("筛选条件")
    city_tiers = st.multiselect("城市等级", sorted(df["city_tier"].unique()), default=sorted(df["city_tier"].unique()))
    age_groups = st.multiselect("年龄段", sorted(df["age_group"].unique()), default=sorted(df["age_group"].unique()))
    member_levels = st.multiselect("会员等级", sorted(df["member_level"].unique()), default=sorted(df["member_level"].unique()))

df_f = df[df["city_tier"].isin(city_tiers) & df["age_group"].isin(age_groups) & df["member_level"].isin(member_levels)].copy()
touch_f = touchpoints[touchpoints["respondent_id"].isin(df_f["respondent_id"])]

if df_f.empty:
    st.warning("当前筛选条件下没有样本，请调整筛选。")
    st.stop()

sample_size = df_f["respondent_id"].nunique()
awareness = df_f["brand_awareness"].mean()
purchase = df_f["purchase_3m"].mean()
repurchase = df_f["repurchase_intent"].mean()
nps = nps_value(df_f)
satisfaction = df_f["satisfaction_score"].mean()

col1, col2, col3, col4, col5 = st.columns(5)
col1.metric("样本量", f"{sample_size:,}")
col2.metric("品牌认知率", pct_text(awareness))
col3.metric("近3个月购买率", pct_text(purchase))
col4.metric("复购意向", pct_text(repurchase))
col5.metric("NPS", f"{nps * 100:.1f}")

tab1, tab2, tab3, tab4, tab5 = st.tabs(["品牌漏斗", "交叉分析", "触点分析", "驱动因素", "报告输出"])

with tab1:
    funnel = pd.DataFrame(
        {
            "stage": ["认知", "考虑", "购买", "复购意向"],
            "rate": [
                df_f["brand_awareness"].mean(),
                df_f["brand_consideration"].mean(),
                df_f["purchase_3m"].mean(),
                df_f["repurchase_intent"].mean(),
            ],
        }
    )
    fig = px.bar(funnel, x="stage", y="rate", text=funnel["rate"].map(pct_text), title="品牌转化漏斗")
    fig.update_yaxes(tickformat=".0%")
    st.plotly_chart(fig, use_container_width=True)

    nps_dist = df_f["nps_group"].value_counts().rename_axis("nps_group").reset_index(name="count")
    fig = px.pie(nps_dist, names="nps_group", values="count", title="NPS人群结构")
    st.plotly_chart(fig, use_container_width=True)

with tab2:
    row_field = st.selectbox("选择交叉分析维度", ["city_tier", "gender", "age_group", "income_group", "member_level"])
    metric = st.selectbox("选择分析指标", ["brand_awareness", "brand_consideration", "purchase_3m", "repurchase_intent"])
    cross = cross_tab_rate(df_f, row_field, metric)
    cross["rate_text"] = cross["rate"].map(pct_text)
    fig = px.bar(cross, x=row_field, y="rate", text="rate_text", title=f"{row_field} × {metric}")
    fig.update_yaxes(tickformat=".0%")
    st.plotly_chart(fig, use_container_width=True)
    st.dataframe(cross, use_container_width=True, hide_index=True)

with tab3:
    touch = (
        touch_f.groupby("touchpoint", as_index=False)
        .agg(users=("respondent_id", "nunique"))
        .assign(coverage=lambda d: d["users"] / sample_size)
        .sort_values("users", ascending=False)
    )
    touch["coverage_text"] = touch["coverage"].map(pct_text)
    fig = px.bar(touch, x="users", y="touchpoint", orientation="h", text="coverage_text", title="消费者触点覆盖")
    fig.update_layout(yaxis={"categoryorder": "total ascending"})
    st.plotly_chart(fig, use_container_width=True)
    st.dataframe(touch, use_container_width=True, hide_index=True)

with tab4:
    driver_cols = ["price_score", "product_score", "service_score", "delivery_score"]
    corr = (
        df_f[driver_cols + ["satisfaction_score", "purchase_3m"]]
        .corr(numeric_only=True)[["satisfaction_score", "purchase_3m"]]
        .loc[driver_cols]
        .reset_index()
        .rename(columns={"index": "driver"})
    )
    fig = px.bar(corr, x="driver", y="satisfaction_score", title="满意度驱动因素相关性")
    st.plotly_chart(fig, use_container_width=True)
    st.dataframe(corr, use_container_width=True, hide_index=True)

with tab5:
    st.subheader("自动研究结论")
    summary = build_research_summary(df_f, touch_f)
    for item in summary:
        st.markdown(f"- {item}")
    report_text = "\n".join(summary)
    st.download_button("下载研究结论TXT", report_text, file_name="consumer_research_summary.txt", mime="text/plain")

    st.subheader("字段说明")
    st.dataframe(data["codebook"], use_container_width=True, hide_index=True)
