"""
台灣飛往馬來西亞航班 EDA 互動分析系統（2019–2025）
資料來源：交通部民用航空局「國際及兩岸定期航線班機載客率－按航線及航空公司分（年）」
執行：streamlit run app.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

BASE = Path(__file__).resolve().parent
MAIN_CSV = BASE / "data" / "taiwan_malaysia_2019_2025_by_destination_airline.csv"
AIRPORT_CSV = BASE / "data" / "taiwan_malaysia_2019_2025_by_taiwan_airport.csv"
MONTHLY_CSV = BASE / "data" / "taiwan_malaysia_monthly.csv"

DEST_ORDER = ["吉隆坡", "檳城", "亞庇"]
DIRECTIONS = {
    "出境（台灣 → 馬來西亞）": "out",
    "入境（馬來西亞 → 台灣）": "in",
    "合計（入境＋出境）": "total",
}
METRICS = {"旅客人數": "pax", "飛行班次": "flights", "座位總數": "seats"}
NUM_COLS = [
    "year", "roc_year",
    "total_flights", "total_seats", "total_pax", "total_lf",
    "in_flights", "in_seats", "in_pax", "in_lf",
    "out_flights", "out_seats", "out_pax", "out_lf",
]

st.set_page_config(page_title="為什麼回馬來西亞的機票越來越貴？", page_icon="✈️", layout="wide")


# ---------------------------------------------------------------- 資料載入與清洗
def clean_main(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]
    for c in ["destination", "airline"]:
        if c in df.columns:
            df[c] = df[c].astype(str).str.strip()
    for c in NUM_COLS:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.drop_duplicates()
    df["is_total"] = df["airline"].eq("合計")
    # 衍生欄位：每班座位、每班旅客、重算載客率（驗證用）
    for p in ["out", "in", "total"]:
        df[f"{p}_seats_per_flight"] = df[f"{p}_seats"] / df[f"{p}_flights"]
        df[f"{p}_pax_per_flight"] = df[f"{p}_pax"] / df[f"{p}_flights"]
        df[f"{p}_lf_recalc"] = df[f"{p}_pax"] / df[f"{p}_seats"] * 100
        df[f"{p}_lf_diff"] = (df[f"{p}_lf"] - df[f"{p}_lf_recalc"]).abs()
    return df


@st.cache_data
def load_default():
    main = clean_main(pd.read_csv(MAIN_CSV, encoding="utf-8-sig"))
    airport = pd.read_csv(AIRPORT_CSV, encoding="utf-8-sig")
    airport["taiwan_airport"] = np.where(
        airport["airport_table"].str.contains("桃園"), "桃園",
        np.where(airport["airport_table"].str.contains("高雄"), "高雄", "其他"))
    return main, airport


def agg_year(df: pd.DataFrame, prefix: str) -> pd.DataFrame:
    """以航點合計列彙總逐年（避免合計列與航空公司列重複計算）。"""
    g = (df.groupby("year", as_index=False)
           .agg(flights=(f"{prefix}_flights", "sum"),
                seats=(f"{prefix}_seats", "sum"),
                pax=(f"{prefix}_pax", "sum")))
    g["lf"] = g["pax"] / g["seats"] * 100
    g["seats_per_flight"] = g["seats"] / g["flights"]
    g["pax_yoy"] = g["pax"].pct_change() * 100
    base = g.loc[g["year"] == 2019, "pax"]
    g["recovery_2019"] = g["pax"] / base.iloc[0] * 100 if len(base) else np.nan
    return g


@st.cache_data
def load_monthly():
    m = pd.read_csv(MONTHLY_CSV, encoding="utf-8-sig")
    m["date"] = pd.to_datetime(m["year_month"] + "-01")
    return m.sort_values(["destination", "date"])


def _fc_features(t_idx, month, lag1, lag12):
    return [t_idx,
            np.sin(2 * np.pi * month / 12), np.cos(2 * np.pi * month / 12),
            np.sin(4 * np.pi * month / 12), np.cos(4 * np.pi * month / 12),
            lag1, lag12]


@st.cache_data
def monthly_forecast():
    """2025 回測（expanding window 一步預測）＋ 2026Q1 遞迴預測。
    模型：seasonal naive / 線性迴歸 / 隨機森林，訓練資料 2023–2025。"""
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.linear_model import LinearRegression

    m = load_monthly()
    rows, bt_rows = [], []
    for dest in DEST_ORDER:
        s = m[(m.destination == dest) & (m.year >= 2023)].reset_index(drop=True)
        y = s["out_pax"].values.astype(float)
        months = s["month"].values
        X, Y, meta = [], [], []
        for i in range(12, len(s)):
            X.append(_fc_features(i, months[i], y[i - 1], y[i - 12]))
            Y.append(y[i]); meta.append(i)
        X, Y = np.array(X), np.array(Y)

        def make(model):
            return (LinearRegression() if model == "linear" else
                    RandomForestRegressor(n_estimators=500, max_depth=6,
                                          min_samples_leaf=2, random_state=42))

        preds = {"seasonal_naive": [], "linear": [], "random_forest": []}
        for ti in range(24, 36):
            tr = [j for j, i in enumerate(meta) if i < ti]
            x_t = np.array([_fc_features(ti, months[ti], y[ti - 1], y[ti - 12])])
            preds["seasonal_naive"].append(y[ti - 12])
            for model in ("linear", "random_forest"):
                preds[model].append(float(make(model).fit(X[tr], Y[tr]).predict(x_t)[0]))
        actual = y[24:36]
        mape = {k: float(np.mean(np.abs((actual - np.array(v)) / actual)) * 100)
                for k, v in preds.items()}
        best = min(mape, key=mape.get)
        for k, v in preds.items():
            bt_rows.append({"航點": dest, "模型": k, "2025回測MAPE(%)": round(mape[k], 2),
                            "MAE(人)": round(float(np.mean(np.abs(actual - np.array(v)))))})

        hist = list(y)
        mdl = make(best).fit(X, Y) if best != "seasonal_naive" else None
        q4 = s[(s.year == 2025) & (s.month >= 10)]
        seats_day = q4["out_seats"].sum() / 92
        for k, mth in enumerate([1, 2, 3]):
            ti = 36 + k
            p = hist[ti - 12] if best == "seasonal_naive" else float(
                mdl.predict(np.array([_fc_features(ti, mth, hist[ti - 1], hist[ti - 12])]))[0])
            hist.append(p)
            seats = seats_day * [31, 28, 31][k]
            rows.append({"航點": dest, "月份": f"2026-{mth:02d}", "最佳模型": best,
                         "預測出境旅客": round(p),
                         "區間下限": round(p * (1 - mape[best] / 100)),
                         "區間上限": round(p * (1 + mape[best] / 100)),
                         "假設座位(2025Q4日均)": round(seats),
                         "隱含載客率(%)": round(p / seats * 100, 1)})
    return pd.DataFrame(rows), pd.DataFrame(bt_rows)


def fmt(n, digits=0):
    if pd.isna(n):
        return "—"
    return f"{n:,.{digits}f}"


# ---------------------------------------------------------------- 側邊欄篩選
st.title("✈️ 為什麼回馬來西亞的機票越來越貴？")
st.caption("小飛機、高頻率——2019–2025 台灣—馬來西亞航線數據 EDA｜吉隆坡、檳城、亞庇｜資料來源：交通部民用航空局年度定期航線載客率統計（表53）")
st.caption("說明：民航局統計並無票價資料，本專題以座位供給與載客率解釋票價壓力；文中票價數字為比價平台搜尋價，非實際售票價。")

main_df, airport_df = load_default()

with st.sidebar:
    st.header("篩選條件")
    uploaded = st.file_uploader("上傳同格式 CSV 取代主資料（選填）", type=["csv"])
    if uploaded is not None:
        try:
            main_df = clean_main(pd.read_csv(uploaded, encoding="utf-8-sig"))
            st.success(f"已載入上傳資料：{len(main_df)} 列")
        except Exception as e:
            st.error(f"讀取失敗，改用預設資料：{e}")

    years = sorted(main_df["year"].dropna().unique().astype(int))
    year_range = st.slider("年份範圍", min(years), max(years), (min(years), max(years)))
    dests = st.multiselect("馬來西亞航點", DEST_ORDER,
                           default=[d for d in DEST_ORDER if d in set(main_df["destination"])])
    airline_options = sorted(main_df.loc[~main_df["is_total"], "airline"].unique())
    airlines = st.multiselect("航空公司（明細分析用）", airline_options, default=airline_options)
    direction_label = st.radio("方向", list(DIRECTIONS), index=0)
    prefix = DIRECTIONS[direction_label]
    metric_label = st.selectbox("主要指標", list(METRICS), index=0)
    metric = METRICS[metric_label]
    st.divider()
    st.caption("注意：CSV 同時含「航點合計列」與「航空公司明細列」，"
               "系統彙總時只用合計列、排名時只用明細列，避免重複計算。")

totals = main_df[main_df["is_total"] & main_df["destination"].isin(dests)
                 & main_df["year"].between(*year_range)].copy()
detail = main_df[~main_df["is_total"] & main_df["destination"].isin(dests)
                 & main_df["airline"].isin(airlines)
                 & main_df["year"].between(*year_range)].copy()

if totals.empty:
    st.warning("目前篩選條件下沒有資料，請放寬年份或航點。")
    st.stop()

yearly = agg_year(totals, prefix)
latest = yearly.iloc[-1]
peak = yearly.loc[yearly["pax"].idxmax()]
trough = yearly.loc[yearly["pax"].idxmin()]

tab_overview, tab_eda, tab_trend, tab_airline, tab_airport, tab_forecast, tab_data = st.tabs(
    ["📊 總覽", "🔍 EDA 資料品質", "📈 趨勢與結構", "🛫 航空公司", "🇹🇼 台灣出發機場",
     "🔮 月別預測", "🗂️ 資料表與下載"])

# ---------------------------------------------------------------- 總覽
with tab_overview:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric(f"{int(latest['year'])} 年{metric_label}",
              fmt(latest[metric]) if metric != "pax" else fmt(latest["pax"]))
    c2.metric(f"{int(latest['year'])} 年載客率", f"{latest['lf']:.1f}%")
    c3.metric("旅客最高年份", f"{int(peak['year'])} 年", fmt(peak["pax"]) + " 人")
    c4.metric("旅客最低年份", f"{int(trough['year'])} 年", fmt(trough["pax"]) + " 人")

    fig = px.line(yearly, x="year", y="pax", markers=True,
                  title=f"逐年旅客人數（{direction_label}）",
                  labels={"year": "年份", "pax": "旅客人數"})
    fig.update_xaxes(dtick=1)
    st.plotly_chart(fig, width="stretch")

    st.subheader("自動洞察（依目前篩選即時計算）")
    insights = []
    if 2019 in set(yearly["year"]) and len(yearly) > 1:
        rec = latest["recovery_2019"]
        insights.append(f"{int(latest['year'])} 年旅客為 2019 年的 **{rec:.1f}%**，"
                        f"載客率 {latest['lf']:.1f}%。")
    if len(yearly) > 1:
        yoy = yearly.iloc[-1]["pax_yoy"]
        insights.append(f"最新一年旅客年增率 **{yoy:+.1f}%**，"
                        f"每班平均座位 {latest['seats_per_flight']:.0f} 個。")
    dest_latest = totals[totals["year"] == latest["year"]].copy()
    if len(dest_latest):
        dest_latest["share"] = dest_latest[f"{prefix}_pax"] / dest_latest[f"{prefix}_pax"].sum() * 100
        top = dest_latest.loc[dest_latest["share"].idxmax()]
        insights.append(f"{int(latest['year'])} 年最大航點是 **{top['destination']}**，"
                        f"占旅客 {top['share']:.1f}%。")
        best_lf = dest_latest.loc[dest_latest[f"{prefix}_lf"].idxmax()]
        insights.append(f"載客率最高航點是 **{best_lf['destination']}**"
                        f"（{best_lf[f'{prefix}_lf']:.1f}%）。")
    for text in insights:
        st.markdown(f"- {text}")

    st.dataframe(yearly.style.format({
        "flights": "{:,.0f}", "seats": "{:,.0f}", "pax": "{:,.0f}",
        "lf": "{:.1f}", "seats_per_flight": "{:.1f}",
        "pax_yoy": "{:+.1f}", "recovery_2019": "{:.1f}"}),
        width="stretch", hide_index=True)

# ---------------------------------------------------------------- EDA
with tab_eda:
    st.subheader("資料形狀與完整性")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("總列數", len(main_df))
    c2.metric("欄位數", len(main_df.columns))
    c3.metric("航點合計列", int(main_df["is_total"].sum()))
    c4.metric("航空公司明細列", int((~main_df["is_total"]).sum()))

    quality = pd.DataFrame({
        "欄位": main_df.columns,
        "型別": [str(t) for t in main_df.dtypes],
        "缺失數": main_df.isna().sum().values,
        "缺失率(%)": (main_df.isna().mean() * 100).round(2).values,
        "唯一值數": [main_df[c].nunique() for c in main_df.columns],
    })
    st.dataframe(quality, width="stretch", hide_index=True)
    st.caption(f"重複列：{int(main_df.duplicated().sum())} 列。"
               "2021 年亞庇在原表無航線紀錄，屬結構性缺失（停飛），不是資料錯誤，不應補 0 參與平均。")

    st.subheader("邏輯驗證")
    checks = []
    # 1) 航空公司明細加總 = 航點合計
    detail_all = main_df[~main_df["is_total"]]
    summed = (detail_all.groupby(["year", "destination"])[f"{prefix}_pax"].sum()
              .rename("detail_sum").reset_index())
    merged = main_df[main_df["is_total"]].merge(summed, on=["year", "destination"], how="left")
    max_diff = (merged[f"{prefix}_pax"] - merged["detail_sum"]).abs().max()
    checks.append(("航空公司明細加總 = 航點合計（旅客）", f"最大差異 {fmt(max_diff)} 人"))
    # 2) 入境 + 出境 = 合計
    io_diff = (main_df["in_pax"] + main_df["out_pax"] - main_df["total_pax"]).abs().max()
    checks.append(("入境 + 出境 = 合計（旅客）", f"最大差異 {fmt(io_diff)} 人"))
    # 3) 載客率重算
    lf_diff = main_df[f"{prefix}_lf_diff"].max()
    checks.append(("載客率 = 旅客 ÷ 座位（重算比對）", f"最大差異 {lf_diff:.3f} 個百分點"))
    st.dataframe(pd.DataFrame(checks, columns=["檢查項目", "結果"]),
                 width="stretch", hide_index=True)

    st.subheader("數值欄位敘述統計（航空公司明細列）")
    desc_cols = [f"{prefix}_flights", f"{prefix}_seats", f"{prefix}_pax", f"{prefix}_lf",
                 f"{prefix}_seats_per_flight", f"{prefix}_pax_per_flight"]
    st.dataframe(detail_all[desc_cols].describe().T.style.format("{:,.1f}"), width="stretch")

    col_a, col_b = st.columns(2)
    with col_a:
        fig = px.histogram(detail_all, x=f"{prefix}_lf", nbins=20, color="destination",
                           title="航空公司×航點×年 載客率分布",
                           labels={f"{prefix}_lf": "載客率 (%)", "destination": "航點"})
        st.plotly_chart(fig, width="stretch")
    with col_b:
        fig = px.box(detail_all, x="destination", y=f"{prefix}_lf", points="all",
                     title="各航點載客率分布與離群值",
                     labels={"destination": "航點", f"{prefix}_lf": "載客率 (%)"})
        st.plotly_chart(fig, width="stretch")

    st.subheader("相關係數矩陣（明細列）")
    corr = detail_all[desc_cols + ["year"]].corr(numeric_only=True)
    fig = px.imshow(corr, text_auto=".2f", color_continuous_scale="RdBu_r", zmin=-1, zmax=1,
                    title="Pearson 相關係數")
    st.plotly_chart(fig, width="stretch")
    st.caption("班次、座位、旅客高度相關屬預期結果；載客率與規模的相關性才是判讀重點。"
               "疫情年份（2020–2022）是強烈結構斷點，相關係數會被這段期間主導。")

# ---------------------------------------------------------------- 趨勢與結構
with tab_trend:
    st.subheader(f"逐年{metric_label}：航點堆疊")
    fig = px.bar(totals, x="year", y=f"{prefix}_{metric}", color="destination",
                 category_orders={"destination": DEST_ORDER},
                 title=f"{direction_label}｜{metric_label}",
                 labels={"year": "年份", f"{prefix}_{metric}": metric_label, "destination": "航點"})
    fig.update_xaxes(dtick=1)
    st.plotly_chart(fig, width="stretch")

    col_a, col_b = st.columns(2)
    with col_a:
        share = totals.copy()
        share["share"] = (share.groupby("year")[f"{prefix}_pax"]
                          .transform(lambda s: s / s.sum() * 100))
        fig = px.area(share, x="year", y="share", color="destination", groupnorm="percent",
                      category_orders={"destination": DEST_ORDER},
                      title="旅客航點占比 (%)",
                      labels={"year": "年份", "share": "占比 (%)", "destination": "航點"})
        fig.update_xaxes(dtick=1)
        st.plotly_chart(fig, width="stretch")
    with col_b:
        fig = px.line(totals, x="year", y=f"{prefix}_lf", color="destination", markers=True,
                      category_orders={"destination": DEST_ORDER},
                      title="各航點載客率 (%)",
                      labels={"year": "年份", f"{prefix}_lf": "載客率 (%)", "destination": "航點"})
        fig.update_xaxes(dtick=1)
        st.plotly_chart(fig, width="stretch")

    st.subheader("載客率熱力圖（年 × 航點）")
    pivot = totals.pivot_table(index="destination", columns="year",
                               values=f"{prefix}_lf", aggfunc="mean")
    pivot = pivot.reindex([d for d in DEST_ORDER if d in pivot.index])
    fig = px.imshow(pivot, text_auto=".1f", color_continuous_scale="YlGnBu",
                    labels={"x": "年份", "y": "航點", "color": "載客率 (%)"})
    st.plotly_chart(fig, width="stretch")

    st.subheader("復甦指數（2019 = 100，旅客）")
    base = totals[totals["year"] == 2019].set_index("destination")[f"{prefix}_pax"]
    rec = totals.copy()
    rec["recovery"] = rec.apply(
        lambda r: r[f"{prefix}_pax"] / base.get(r["destination"], np.nan) * 100, axis=1)
    fig = px.line(rec, x="year", y="recovery", color="destination", markers=True,
                  category_orders={"destination": DEST_ORDER},
                  labels={"year": "年份", "recovery": "指數", "destination": "航點"})
    fig.add_hline(y=100, line_dash="dash")
    fig.update_xaxes(dtick=1)
    st.plotly_chart(fig, width="stretch")

# ---------------------------------------------------------------- 航空公司
with tab_airline:
    if detail.empty:
        st.info("目前篩選下沒有航空公司明細。")
    else:
        rank_year = st.select_slider("排名年份", options=sorted(detail["year"].unique().astype(int)),
                                     value=int(detail["year"].max()))
        rank = (detail[detail["year"] == rank_year]
                .groupby("airline", as_index=False)
                .agg(flights=(f"{prefix}_flights", "sum"), seats=(f"{prefix}_seats", "sum"),
                     pax=(f"{prefix}_pax", "sum")))
        rank["lf"] = rank["pax"] / rank["seats"] * 100
        rank["share"] = rank["pax"] / rank["pax"].sum() * 100
        rank = rank.sort_values("pax", ascending=True)

        fig = px.bar(rank, x="pax", y="airline", orientation="h", color="lf",
                     color_continuous_scale="YlGnBu",
                     title=f"{rank_year} 年航空公司旅客排名（顏色 = 載客率）",
                     labels={"pax": "旅客人數", "airline": "航空公司", "lf": "載客率 (%)"},
                     hover_data={"flights": ":,.0f", "seats": ":,.0f", "share": ":.1f"})
        st.plotly_chart(fig, width="stretch")
        st.dataframe(rank.sort_values("pax", ascending=False).style.format({
            "flights": "{:,.0f}", "seats": "{:,.0f}", "pax": "{:,.0f}",
            "lf": "{:.1f}", "share": "{:.1f}"}), width="stretch", hide_index=True)

        st.subheader("航空公司市占率變化（旅客）")
        share = (detail.groupby(["year", "airline"], as_index=False)[f"{prefix}_pax"].sum())
        share["share"] = share.groupby("year")[f"{prefix}_pax"].transform(lambda s: s / s.sum() * 100)
        fig = px.area(share, x="year", y="share", color="airline", groupnorm="percent",
                      labels={"year": "年份", "share": "市占率 (%)", "airline": "航空公司"})
        fig.update_xaxes(dtick=1)
        st.plotly_chart(fig, width="stretch")

        st.subheader("規模 vs 載客率（每點 = 航空公司×航點×年）")
        fig = px.scatter(detail, x=f"{prefix}_seats", y=f"{prefix}_pax",
                         size=f"{prefix}_flights", color="destination",
                         hover_name="airline", hover_data=["year", f"{prefix}_lf"],
                         category_orders={"destination": DEST_ORDER},
                         labels={f"{prefix}_seats": "座位總數", f"{prefix}_pax": "旅客人數",
                                 "destination": "航點"})
        st.plotly_chart(fig, width="stretch")
        st.caption("點越靠近右上代表規模越大；斜率即載客率。疫情年份的點會明顯偏離主趨勢。")

# ---------------------------------------------------------------- 台灣出發機場
with tab_airport:
    ap = airport_df[airport_df["destination"].isin(dests)
                    & airport_df["year"].between(*year_range)].copy()
    if ap.empty:
        st.info("目前篩選下沒有出發機場資料。")
    else:
        fig = px.bar(ap, x="year", y="out_pax", color="taiwan_airport",
                     facet_col="destination",
                     category_orders={"destination": DEST_ORDER},
                     title="出境旅客：台灣出發機場 × 馬來西亞航點",
                     labels={"year": "年份", "out_pax": "出境旅客", "taiwan_airport": "出發機場",
                             "destination": "航點"})
        fig.update_xaxes(dtick=1)
        st.plotly_chart(fig, width="stretch")
        st.dataframe(ap[["year", "taiwan_airport", "destination", "out_flights",
                         "out_seats", "out_pax", "out_lf", "in_pax"]]
                     .sort_values(["year", "destination", "taiwan_airport"])
                     .style.format({"out_flights": "{:,.0f}", "out_seats": "{:,.0f}",
                                    "out_pax": "{:,.0f}", "out_lf": "{:.1f}", "in_pax": "{:,.0f}"}),
                     width="stretch", hide_index=True)
        st.caption("檳城全由桃園出發；高雄有吉隆坡與亞庇航線。")

# ---------------------------------------------------------------- 月別預測
with tab_forecast:
    monthly = load_monthly()
    st.subheader("月別出境旅客趨勢（2019、2023–2025）")
    fig = px.line(monthly, x="date", y="out_pax", color="destination", markers=True,
                  category_orders={"destination": DEST_ORDER},
                  labels={"date": "月份", "out_pax": "出境旅客", "destination": "航點"})
    st.plotly_chart(fig, width="stretch")
    st.caption("月別資料：民航局表36（2019 全年＋2023–2025 共 48 個月）；"
               "各年月份加總與年度表53完全一致（差異 0）。2020–2022 疫情期間刻意不納入訓練。")

    st.subheader("季節指數（全年平均 = 100）")
    season_rows = []
    for dest in DEST_ORDER:
        for label, years in [("2019", [2019]), ("2023–2025", [2023, 2024, 2025])]:
            sub = monthly[(monthly.destination == dest) & monthly.year.isin(years)]
            idx = sub.groupby("month")["out_pax"].mean() / sub["out_pax"].mean() * 100
            for mth, v in idx.items():
                season_rows.append({"航點": dest, "期間": label, "月份": int(mth),
                                    "季節指數": round(float(v), 1)})
    season_df = pd.DataFrame(season_rows)
    fig = px.line(season_df, x="月份", y="季節指數", color="航點", line_dash="期間",
                  markers=True, category_orders={"航點": DEST_ORDER})
    fig.add_hline(y=100, line_dash="dot")
    fig.update_xaxes(dtick=1)
    st.plotly_chart(fig, width="stretch")

    st.subheader("2026 年 1–3 月預測（出境旅客）")
    fc_df, bt_df = monthly_forecast()
    st.dataframe(fc_df.style.format({"預測出境旅客": "{:,.0f}", "區間下限": "{:,.0f}",
                                     "區間上限": "{:,.0f}", "假設座位(2025Q4日均)": "{:,.0f}",
                                     "隱含載客率(%)": "{:.1f}"}),
                 width="stretch", hide_index=True)
    st.caption("區間 = 預測值 ± 該航點最佳模型的 2025 回測 MAPE。"
               "隱含載客率以 2025Q4 每日座位推估運能；若超過 100%，代表需求預測高於近期運能，"
               "實際旅客將受座位上限約束（或航空公司需加班）。")
    st.subheader("2025 年回測（expanding window 一步預測）")
    st.dataframe(bt_df, width="stretch", hide_index=True)

# ---------------------------------------------------------------- 資料表與下載
with tab_data:
    st.subheader("篩選後資料（航點合計列）")
    st.dataframe(totals, width="stretch", hide_index=True)
    st.download_button("下載篩選後合計列 CSV",
                       totals.to_csv(index=False).encode("utf-8-sig"),
                       "taiwan_malaysia_filtered_totals.csv", "text/csv")
    st.subheader("篩選後資料（航空公司明細列）")
    st.dataframe(detail, width="stretch", hide_index=True)
    st.download_button("下載篩選後明細列 CSV",
                       detail.to_csv(index=False).encode("utf-8-sig"),
                       "taiwan_malaysia_filtered_detail.csv", "text/csv")
    st.divider()
    st.markdown(
        "**資料定義**：定期航線統計；載客人數包含過境旅客，以進出台灣國際機場的首站／末站為基準。"
        "載客率一律以總旅客 ÷ 總座位加權計算，不直接平均百分比。"
        "原始來源：交通部民用航空局表53（108–114 年）。")
