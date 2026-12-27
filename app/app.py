import numpy as np, pandas as pd, streamlit as st
import plotly.graph_objects as go

CLOCKS = ["horvath2013", "hannum", "skinandblood", "dnamphenoage", "altumage"]
st.set_page_config(page_title="Epigenetic clock reliability (research prototype)", layout="wide")


@st.cache_data
def load():
    r165 = pd.read_csv("processed/gse165179_clocks.csv", index_col=0)
    c142 = pd.read_csv("processed/gse142439_clocks.csv")
    c54 = pd.read_csv("processed/gse54848_clocks.csv")
    rel165 = pd.read_csv("processed/reliability_v0_gse165179.csv")
    rel142 = pd.read_csv("processed/reliability_v0_gse142439.csv", index_col=0)
    return r165, c142, c54, rel165, rel142


def control_and_effects(r):
    key = ["donor", "days", "exp"]
    fin = r[r["kind"].isin(["neg", "failed", "transient"])]
    g = lambda k: fin[fin["kind"] == k].groupby(key)[CLOCKS].mean()
    neg, fail, trn = g("neg"), g("failed"), g("transient")
    return (fail - neg).dropna(), (trn - neg).dropna()


def band_plot(lo, hi, points, title):
    fig = go.Figure()
    for c in CLOCKS:
        fig.add_trace(go.Scatter(x=[c, c], y=[lo[c], hi[c]], mode="lines",
                                 line=dict(width=26, color="lightgray"), showlegend=False, hoverinfo="skip"))
    for name, vals in points.items():
        fig.add_trace(go.Scatter(x=CLOCKS, y=[vals[c] for c in CLOCKS], mode="markers",
                                 name=name, marker=dict(size=11)))
    fig.add_hline(y=0, line_dash="dot")
    fig.update_layout(title=title, yaxis_title="Predicted change (years)", height=480)
    return fig


r165, c142, c54, rel165, rel142 = load()
ctrl, eff = control_and_effects(r165)
lo, hi = ctrl.min(), ctrl.max()

st.sidebar.title("Reliability explorer")
page = st.sidebar.radio("View", ["Overview", "GSE142439 donors", "GSE165179 conditions",
                                 "GSE54848 time course", "Method and limits"])
st.sidebar.caption("Research prototype. Not a medical or diagnostic tool.")

if page == "Overview":
    st.title("Is a lower predicted epigenetic age evidence of rejuvenation?")
    st.write("This prototype compares the change in predicted age from five published clocks against the "
             "variation seen in control cells, and flags where clocks or replicate experiments disagree.")
    st.write("Gray bars in the charts show the range of changes seen in control cells "
             "(failed-to-reprogram versus negative control fibroblasts, GSE165179, 21 pairs from 3 donors).")
    st.dataframe((hi - lo).round(1).rename("control range width (years)"))

elif page == "GSE142439 donors":
    st.header("GSE142439: 4-day transient OSKMLN, Treated minus Normal")
    rows = {p: {k: float(s[s["treated"] == True][k].iloc[0] - s[s["treated"] == False][k].iloc[0]) for k in CLOCKS}
            for p, s in c142.groupby("person")}
    sel = st.multiselect("Donors", sorted(rows), default=sorted(rows))
    st.plotly_chart(band_plot(lo, hi, {f"Person {p}": pd.Series(rows[p]) for p in sel},
                              "Change per donor against the GSE165179 control range"), use_container_width=True)
    st.dataframe(rel142)
    st.caption("The control range comes from a different protocol, cell type mix and normalisation, "
               "so it is an approximate noise floor.")

elif page == "GSE165179 conditions":
    st.header("GSE165179: maturation-phase transient reprogramming")
    donors = sorted(eff.index.get_level_values("donor").unique())
    d = st.selectbox("Donor", donors)
    days = sorted(eff.xs(d, level="donor").index.get_level_values("days").unique(), key=float)
    n = st.selectbox("Days of reprogramming", days)
    sub = eff.xs(d, level="donor").xs(n, level="days")
    st.plotly_chart(band_plot(lo, hi, {f"experiment {e}": sub.loc[e] for e in sub.index},
                              f"{d}, {n} days: transient minus negative control"), use_container_width=True)
    m = rel165[(rel165["donor"] == d) & (rel165["days"].astype(float) == float(n))]
    st.dataframe(m)

elif page == "GSE54848 time course":
    st.header("GSE54848: fibroblast to iPSC (no chronological age available)")
    order = ["Day0", "Day3", "Day7", "Day11", "Day15", "Day20", "Day28", "p1", "p2", "p3", "H9", "201B7"]
    avail = [c for c in CLOCKS if c in c54.columns]
    g = c54.groupby("group")[avail].mean().reindex(order)
    fig = go.Figure()
    for c in avail:
        fig.add_trace(go.Scatter(x=order, y=g[c], mode="lines+markers", name=c))
    fig.update_layout(yaxis_title="Predicted age (years)", height=480)
    st.plotly_chart(fig, use_container_width=True)
    st.caption("Several clocks floor near zero in pluripotent cells, so values after day 20 carry little information.")

else:
    st.header("Method and limits")
    st.markdown("""
- Noise floor: min and max of 21 control changes per clock (3 donors); a distribution-free interval whose coverage is
  about 91% only if the pairs were independent, which they are not.
- Categories use my own design choices (3 of 5 clocks; 2 clocks for replicate disagreement); these are not validated.
- "No change beyond control variation" means undetectable against this noise, not absence of an effect.
- Clocks differ in what they were trained to predict; disagreement means the conclusion depends on the clock.
- Independent expression evidence has not been assessed.
""")