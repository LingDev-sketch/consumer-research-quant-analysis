from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
OUTPUT = DATA_DIR / "sample_consumer_research.xlsx"


def weighted_choice(rng: np.random.Generator, values: list[str], probs: list[float], size: int) -> np.ndarray:
    return rng.choice(values, size=size, p=np.array(probs) / np.sum(probs))


def make_data(n: int = 1200, seed: int = 20260704) -> dict[str, pd.DataFrame]:
    rng = np.random.default_rng(seed)

    respondents = pd.DataFrame(
        {
            "respondent_id": [f"R{i:05d}" for i in range(1, n + 1)],
            "city_tier": weighted_choice(rng, ["一线", "新一线", "二线", "三线及以下"], [0.22, 0.32, 0.28, 0.18], n),
            "gender": weighted_choice(rng, ["女性", "男性"], [0.58, 0.42], n),
            "age_group": weighted_choice(rng, ["18-24", "25-34", "35-44", "45+"], [0.20, 0.42, 0.25, 0.13], n),
            "income_group": weighted_choice(rng, ["<8k", "8k-15k", "15k-25k", "25k+"], [0.25, 0.38, 0.24, 0.13], n),
            "member_level": weighted_choice(rng, ["非会员", "普通会员", "高价值会员"], [0.45, 0.40, 0.15], n),
        }
    )

    base_satisfaction = (
        6.2
        + respondents["income_group"].map({"<8k": -0.2, "8k-15k": 0.0, "15k-25k": 0.2, "25k+": 0.3}).to_numpy()
        + respondents["member_level"].map({"非会员": -0.3, "普通会员": 0.1, "高价值会员": 0.5}).to_numpy()
        + rng.normal(0, 1.1, n)
    )
    satisfaction = np.clip(np.round(base_satisfaction, 0), 1, 10).astype(int)
    nps_score = np.clip(satisfaction + rng.integers(-2, 3, n), 0, 10)

    awareness_prob = 0.62 + (respondents["city_tier"].isin(["一线", "新一线"]).to_numpy() * 0.12)
    awareness = rng.random(n) < awareness_prob
    consideration = awareness & (rng.random(n) < (0.58 + (satisfaction - 6) * 0.035))
    purchase = consideration & (rng.random(n) < (0.42 + (respondents["member_level"].eq("高价值会员").to_numpy() * 0.12)))
    repurchase = purchase & (rng.random(n) < (0.48 + (satisfaction - 6) * 0.04))

    channels = ["抖音", "小红书", "天猫", "京东", "线下门店", "朋友推荐", "品牌私域"]
    channel_rows = []
    for respondent_id, level in zip(respondents["respondent_id"], respondents["member_level"]):
        k = int(rng.integers(1, 4))
        probs = np.array([0.20, 0.18, 0.18, 0.14, 0.12, 0.10, 0.08])
        if level == "高价值会员":
            probs += np.array([0.00, 0.00, 0.02, 0.02, 0.02, 0.00, 0.08])
        picked = rng.choice(channels, size=k, replace=False, p=probs / probs.sum())
        for channel in picked:
            channel_rows.append({"respondent_id": respondent_id, "touchpoint": channel})

    survey = pd.DataFrame(
        {
            "respondent_id": respondents["respondent_id"],
            "brand_awareness": awareness.astype(int),
            "brand_consideration": consideration.astype(int),
            "purchase_3m": purchase.astype(int),
            "repurchase_intent": repurchase.astype(int),
            "satisfaction_score": satisfaction,
            "nps_score": nps_score,
            "price_score": np.clip(np.round(satisfaction + rng.normal(-0.4, 1.2, n), 0), 1, 10).astype(int),
            "product_score": np.clip(np.round(satisfaction + rng.normal(0.2, 1.0, n), 0), 1, 10).astype(int),
            "service_score": np.clip(np.round(satisfaction + rng.normal(0.0, 1.3, n), 0), 1, 10).astype(int),
            "delivery_score": np.clip(np.round(satisfaction + rng.normal(-0.1, 1.1, n), 0), 1, 10).astype(int),
        }
    )

    touchpoints = pd.DataFrame(channel_rows)

    codebook = pd.DataFrame(
        [
            {"field": "brand_awareness", "meaning": "是否知道品牌", "coding": "1=知道, 0=不知道"},
            {"field": "brand_consideration", "meaning": "是否进入购买考虑", "coding": "1=考虑, 0=不考虑"},
            {"field": "purchase_3m", "meaning": "近3个月是否购买", "coding": "1=购买, 0=未购买"},
            {"field": "repurchase_intent", "meaning": "是否有复购意向", "coding": "1=有, 0=无"},
            {"field": "nps_score", "meaning": "推荐意愿评分", "coding": "0-10分"},
            {"field": "touchpoint", "meaning": "消费者接触渠道", "coding": "多选题拆成长表"},
        ]
    )

    return {
        "respondents": respondents,
        "survey": survey,
        "touchpoints": touchpoints,
        "codebook": codebook,
    }


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    data = make_data()
    with pd.ExcelWriter(OUTPUT, engine="openpyxl") as writer:
        for sheet, df in data.items():
            df.to_excel(writer, sheet_name=sheet, index=False)
    print(OUTPUT)


if __name__ == "__main__":
    main()
