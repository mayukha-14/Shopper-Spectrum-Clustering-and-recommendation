import difflib
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import normalize

try:
    import altair as alt          # it is installed together with streamlit
except ImportError:
    alt = None

st.set_page_config(page_title="Shopper Spectrum", page_icon="🛒", layout="wide")

BASE = Path(__file__).resolve().parent

SEGMENT_ORDER = ["High-Value", "Regular", "Occasional", "At-Risk"]
SEGMENT_COLORS = ["#2CA02C", "#1F77B4", "#FF7F0E", "#D62728"]
VARIABLES = ["Recency", "Frequency", "Monetary"]
AXIS_TITLES = {"Recency": "Recency (days since last purchase)", "Frequency": "Frequency (number of purchases)",
               "Monetary": "Monetary (total spend)"}

# icon, meaning and suggested action of every segment
SEGMENT_INFO = {
    "High-Value": ("🌟", "Recent, frequent buyers who spend the most.",
                   "Reward them: loyalty program, early access to new products, personal offers."),
    "Regular": ("🙂", "Steady purchasers, but not premium spenders.",
                "Increase the basket size: cross-sell with recommendations and bundle offers."),
    "Occasional": ("🛍️", "Rare, occasional purchases with low spend.",
                   "Bring them back: reminder emails and small discounts."),
    "At-Risk": ("⚠️", "They have not purchased for a long time.",
                "Win them back: 'we miss you' emails, special discounts and feedback surveys."),
}


# ----------------------------------------------------------------------------
# Loading the saved files (cached, so they are read only one time)
# ----------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def load_segmentation():
    path = BASE / "rfm_kmeans_model.joblib"
    return joblib.load(path) if path.exists() else None


@st.cache_resource(show_spinner=False)
def load_recommender():
    path = BASE / "product_recommender.joblib"
    if not path.exists():
        return None
    data = joblib.load(path)
    data["item_user"] = data["item_user"].tocsr()
    data["popularity"] = data["item_user"].getnnz(axis=1)       # number of customers who bought each product
    data["index"] = {name: i for i, name in enumerate(data["products"])}
    return data


@st.cache_resource(show_spinner=False)
def product_positions():
    """2D position of every product (SVD of the cosine normalized product vectors), used for the product map"""
    data = load_recommender()
    return TruncatedSVD(n_components=2, random_state=42).fit_transform(normalize(data["item_user"]))


def md_safe(text):
    """stops special characters of the product names from changing the markdown formatting"""
    return "".join("\\" + c if c in "\\`*_[]#$<>~|" else c for c in str(text))


def show_chart(chart):
    """draws an altair chart (newer streamlit versions use width='stretch', older ones use_container_width)"""
    if alt is None or chart is None:
        st.info("The chart needs the altair library (it is installed together with streamlit).")
        return
    try:
        st.altair_chart(chart, width="stretch")
    except Exception:
        st.altair_chart(chart, use_container_width=True)


# ----------------------------------------------------------------------------
# Customer segmentation helpers
# ----------------------------------------------------------------------------
def predict_segment(seg, recency, frequency, monetary):
    """same steps as in the notebook: log1p -> scaler -> kmeans"""
    x = np.log1p([[recency, frequency, monetary]])
    cluster = int(seg["model"].predict(seg["scaler"].transform(x))[0])
    return cluster, seg["segment_names"][cluster]


def centroids(seg):
    """centre of every cluster in the original units (Recency, Frequency, Monetary)"""
    original = np.expm1(seg["scaler"].inverse_transform(seg["model"].cluster_centers_))
    return {seg["segment_names"][c]: original[c] for c in range(len(original))}


def example_customer(seg, label):
    """an example customer = the centre of the segment"""
    r, f, m = centroids(seg)[label]
    return int(round(r)), max(1, int(round(f))), round(float(m), 2)


def segment_regions(seg, axes, fixed_name, fixed_value, limits, n=45):
    """the colour map: the segment of the model for a grid of values (the third value is kept fixed)"""
    names = VARIABLES
    edges = {a: np.geomspace(limits[a][0], limits[a][1], n + 1) for a in axes}
    centres = {a: np.sqrt(edges[a][:-1] * edges[a][1:]) for a in axes}
    gx, gy = np.meshgrid(centres[axes[0]], centres[axes[1]])
    columns = {axes[0]: gx.ravel(), axes[1]: gy.ravel(), fixed_name: np.full(gx.size, float(fixed_value))}
    grid = np.column_stack([columns[v] for v in names])
    clusters = seg["model"].predict(seg["scaler"].transform(np.log1p(grid)))
    x_low, y_low = np.meshgrid(edges[axes[0]][:-1], edges[axes[1]][:-1])
    x_high, y_high = np.meshgrid(edges[axes[0]][1:], edges[axes[1]][1:])
    return pd.DataFrame({"x": x_low.ravel(), "x2": x_high.ravel(), "y": y_low.ravel(), "y2": y_high.ravel(),
                         "Segment": [seg["segment_names"][int(c)] for c in clusters]})


def segment_map(seg, view, pred):
    """segment map of the model with the customer as a star"""
    if alt is None:
        return None
    axes = tuple(view)
    fixed_name = [v for v in VARIABLES if v not in axes][0]
    values = {"Recency": pred["recency"], "Frequency": pred["frequency"], "Monetary": pred["monetary"]}
    centre = centroids(seg)

    # range of the map: around the segment centres and the customer (log scale, so values start from 1)
    limits = {}
    for v in VARIABLES:
        i = VARIABLES.index(v)
        low = max(1.0, min(c[i] for c in centre.values()) / 4)
        high = max(c[i] for c in centre.values()) * 5
        limits[v] = (min(low, max(values[v], 1.0) / 1.5), max(high, max(values[v], 1.0) * 1.5))

    regions = segment_regions(seg, axes, fixed_name, values[fixed_name], limits)
    labels = pd.DataFrame({"x": [max(centre[s][VARIABLES.index(axes[0])], 1.0) for s in centre],
                           "y": [max(centre[s][VARIABLES.index(axes[1])], 1.0) for s in centre],
                           "Segment": list(centre)})
    customer = pd.DataFrame({"x": [max(float(values[axes[0]]), 1.0)], "y": [max(float(values[axes[1]]), 1.0)],
                             "label": ["This customer"]})

    x_enc = alt.X("x:Q", scale=alt.Scale(type="log", domain=list(limits[axes[0]]), nice=False), title=AXIS_TITLES[axes[0]])
    y_enc = alt.Y("y:Q", scale=alt.Scale(type="log", domain=list(limits[axes[1]]), nice=False), title=AXIS_TITLES[axes[1]])
    colour = alt.Color("Segment:N", scale=alt.Scale(domain=SEGMENT_ORDER, range=SEGMENT_COLORS), legend=alt.Legend(title="Segment"))

    layer_regions = alt.Chart(regions).mark_rect(opacity=0.35).encode(x=x_enc, x2="x2", y=y_enc, y2="y2", color=colour,
                                                                       tooltip=["Segment:N"])
    layer_names = alt.Chart(labels).mark_text(fontSize=13, fontWeight="bold").encode(x=x_enc, y=y_enc, text="Segment:N")
    layer_star = alt.Chart(customer).mark_point(shape="diamond", size=420, filled=True, color="#FFD700", stroke="black",
                                                strokeWidth=2).encode(x=x_enc, y=y_enc, tooltip=["label:N"])
    layer_star_text = alt.Chart(customer).mark_text(dy=-18, fontSize=13, fontWeight="bold").encode(x=x_enc, y=y_enc, text="label:N")
    return (layer_regions + layer_names + layer_star + layer_star_text).properties(height=470)


def segment_bar(df, value, title):
    """bar chart with one bar for every segment (the colours of the segments)"""
    if alt is None:
        return None
    return alt.Chart(df).mark_bar().encode(
        x=alt.X("Segment:N", sort=SEGMENT_ORDER, title=None),
        y=alt.Y(value + ":Q", title=title),
        color=alt.Color("Segment:N", scale=alt.Scale(domain=SEGMENT_ORDER, range=SEGMENT_COLORS), legend=None),
        tooltip=["Segment:N", value + ":Q"]).properties(height=300)


# ----------------------------------------------------------------------------
# Product recommendation helpers
# ----------------------------------------------------------------------------
def find_product(query, data):
    """exact match first, then partial match (the most popular one), then the closest spelling"""
    query = query.strip().upper()
    if query in data["index"]:
        return data["index"][query]
    partial = [i for name, i in data["index"].items() if query in name]
    if partial:
        return max(partial, key=lambda i: data["popularity"][i])
    close = difflib.get_close_matches(query, list(data["index"]), n=1, cutoff=0.5)
    return data["index"][close[0]] if close else None


def recommend(idx, data, n=5):
    """cosine similarity of the product with all the other products, top n -> list of (product index, similarity)"""
    sims = cosine_similarity(data["item_user"][idx], data["item_user"]).ravel()
    sims[idx] = -1                                               # not the same product
    top = np.argsort(sims)[::-1][:n]
    return [(int(i), float(sims[i])) for i in top]


def product_map(data, idx, recs):
    """map of all the products: the entered product (star), the 5 recommendations (red) and the other products (grey)"""
    if alt is None:
        return None
    xy = product_positions()
    rec_idx = [i for i, _ in recs]
    base = pd.DataFrame({"product": data["products"], "x": xy[:, 0], "y": xy[:, 1]})
    others = base.drop(index=[idx] + rec_idx)
    chosen = base.iloc[rec_idx].copy()
    chosen["rank"] = [str(r) for r in range(1, len(rec_idx) + 1)]
    mine = base.iloc[[idx]]
    lines = pd.DataFrame({"x": mine["x"].iloc[0], "y": mine["y"].iloc[0], "x2": chosen["x"].values, "y2": chosen["y"].values})

    x_enc = alt.X("x:Q", axis=None)
    y_enc = alt.Y("y:Q", axis=None)
    layer_others = alt.Chart(others).mark_circle(size=28, opacity=0.35, color="#9AA0A6").encode(x=x_enc, y=y_enc, tooltip=["product:N"])
    layer_lines = alt.Chart(lines).mark_rule(color="#888888", strokeDash=[4, 3]).encode(x=x_enc, y=y_enc, x2="x2", y2="y2")
    layer_recs = alt.Chart(chosen).mark_circle(size=190, color="#E4572E").encode(x=x_enc, y=y_enc, tooltip=["product:N"])
    layer_rank = alt.Chart(chosen).mark_text(dy=-16, fontSize=14, fontWeight="bold").encode(x=x_enc, y=y_enc, text="rank:N")
    layer_mine = alt.Chart(mine).mark_point(shape="diamond", size=520, filled=True, color="#FFD700", stroke="black",
                                            strokeWidth=2).encode(x=x_enc, y=y_enc, tooltip=["product:N"])
    return (layer_others + layer_lines + layer_recs + layer_rank + layer_mine).properties(height=470)


# ----------------------------------------------------------------------------
# Page 1 - Home
# ----------------------------------------------------------------------------
def home():
    st.title("🛒 Shopper Spectrum")
    st.subheader("Customer Segmentation and Product Recommendations in E-Commerce")
    st.write("This app is built from the transaction data of an online retail business. "
             "Find the segment of a customer, and get similar products for any product, with the two modules on the left menu.")

    seg = load_segmentation()
    rec = load_recommender()
    if seg is None or rec is None:
        st.warning("Model files are missing. Run the notebook Shopper_Spectrum.ipynb first and keep "
                   "rfm_kmeans_model.joblib and product_recommender.joblib in the same folder as app.py.")
        return

    profile = seg["profile"].copy()
    profile["Segment"] = pd.Categorical(profile["Segment"], categories=SEGMENT_ORDER, ordered=True)
    profile = profile.sort_values("Segment")

    cols = st.columns(4)
    cols[0].metric("Customers segmented", f"{int(profile['Customers'].sum()):,}")
    cols[1].metric("Customer segments", len(profile))
    cols[2].metric("Products", f"{len(rec['products']):,}")
    cols[3].metric("Customers in the recommender", f"{rec['item_user'].shape[1]:,}")

    left, right = st.columns(2)
    with left:
        st.markdown("#### Customers in every segment")
        show_chart(segment_bar(profile.assign(Segment=profile["Segment"].astype(str)), "Customers", "Customers"))
    with right:
        st.markdown("#### Average RFM value of every segment")
        measure = st.radio("Show the average", VARIABLES, horizontal=True, key="home_measure")
        show_chart(segment_bar(profile.assign(Segment=profile["Segment"].astype(str)), measure, "Average " + measure))

    st.markdown("#### Explore a segment")
    tabs = st.tabs([f"{SEGMENT_INFO[s][0]} {s}" for s in SEGMENT_ORDER])
    for tab, name in zip(tabs, SEGMENT_ORDER):
        with tab:
            row = profile[profile["Segment"] == name]
            if row.empty:
                st.write("This segment is not in the model.")
                continue
            row = row.iloc[0]
            icon, meaning, action = SEGMENT_INFO[name]
            st.write(f"**{meaning}**")
            a, b, c, d = st.columns(4)
            a.metric(f"Customers ({row['% of customers']}% of all)", f"{int(row['Customers']):,}")
            b.metric("Average Recency", f"{row['Recency']:.0f} days")
            c.metric("Average Frequency", f"{row['Frequency']:.1f} purchases")
            d.metric("Average Monetary", f"{row['Monetary']:,.0f}")
            st.info(f"**Suggested action:** {action}")

    st.markdown("#### Try it")
    a, b = st.columns(2)
    a.page_link(PAGE_CLUSTERING, label="Predict the segment of a customer", icon="🧩")
    b.page_link(PAGE_RECOMMENDATION, label="Get product recommendations", icon="🛒")


# ----------------------------------------------------------------------------
# Page 2 - Customer Segmentation
# ----------------------------------------------------------------------------
def update_prediction():
    """predicts the segment from the 3 inputs (used by the button, by the inputs and by the examples)"""
    seg = load_segmentation()
    if seg is None:
        return
    r = st.session_state["rfm_recency"]
    f = st.session_state["rfm_frequency"]
    m = st.session_state["rfm_monetary"]
    cluster, label = predict_segment(seg, r, f, m)
    st.session_state["pred"] = {"recency": r, "frequency": f, "monetary": m, "cluster": cluster, "label": label}


def use_example(label):
    seg = load_segmentation()
    r, f, m = example_customer(seg, label)
    st.session_state["rfm_recency"] = r
    st.session_state["rfm_frequency"] = f
    st.session_state["rfm_monetary"] = m
    update_prediction()


def clustering():
    st.title("Customer Segmentation")
    seg = load_segmentation()
    if seg is None:
        st.error("rfm_kmeans_model.joblib was not found. Run the notebook first and keep the file "
                 "in the same folder as app.py.")
        return

    for key, default in [("rfm_recency", 30), ("rfm_frequency", 5), ("rfm_monetary", 500.0)]:
        if key not in st.session_state:
            st.session_state[key] = default
    if "pred" not in st.session_state:
        update_prediction()

    st.caption("Try an example customer (the centre of a segment), or enter the values yourself:")
    cols = st.columns(4)
    for col, name in zip(cols, SEGMENT_ORDER):
        col.button(f"{SEGMENT_INFO[name][0]} {name} example", on_click=use_example, args=(name,), key="example_" + name)

    c1, c2, c3 = st.columns(3)
    c1.number_input("Recency (days since last purchase)", min_value=0, step=1, key="rfm_recency", on_change=update_prediction)
    c2.number_input("Frequency (number of purchases)", min_value=1, step=1, key="rfm_frequency", on_change=update_prediction)
    c3.number_input("Monetary (total spend)", min_value=0.0, step=10.0, format="%.2f", key="rfm_monetary", on_change=update_prediction)
    st.button("Predict Cluster", type="primary", on_click=update_prediction)

    pred = st.session_state["pred"]
    left, right = st.columns([2.6, 1.4])
    with left:
        view_name = st.radio("Segment map (the third value is kept at the value of the customer)",
                             ["Frequency vs Monetary", "Recency vs Monetary", "Recency vs Frequency"],
                             horizontal=True, key="map_view")
        axes = {"Frequency vs Monetary": ("Frequency", "Monetary"), "Recency vs Monetary": ("Recency", "Monetary"),
                "Recency vs Frequency": ("Recency", "Frequency")}[view_name]
        show_chart(segment_map(seg, axes, pred))
        st.caption("The colours show the segment which the model gives for every value. The star is the customer.")

    with right:
        label = pred["label"]
        icon, meaning, action = SEGMENT_INFO.get(label, ("", "", ""))
        st.success(f"{icon} This customer belongs to: **{label}**")
        st.caption(f"Cluster number: {pred['cluster']}")
        if meaning:
            st.write(f"**What it means:** {meaning}")
            st.write(f"**Suggested action:** {action}")

        profile = seg["profile"]
        average = profile[profile["Segment"] == label].iloc[0]
        compare = pd.DataFrame({
            "Recency (days)": [pred["recency"], average["Recency"]],
            "Frequency": [pred["frequency"], average["Frequency"]],
            "Monetary": [pred["monetary"], average["Monetary"]],
        }, index=["This customer", f"Average of {label}"]).round(2)
        st.dataframe(compare)

        st.markdown("**All segments**")
        with st.container(height=260):
            for name in SEGMENT_ORDER:
                row = profile[profile["Segment"] == name]
                if row.empty:
                    continue
                row = row.iloc[0]
                st.markdown(f"**{SEGMENT_INFO[name][0]} {name}** - {row['% of customers']}% of customers")
                st.caption(f"{SEGMENT_INFO[name][1]} Average: {row['Recency']:.0f} days, "
                           f"{row['Frequency']:.1f} purchases, {row['Monetary']:,.0f} spend.")


# ----------------------------------------------------------------------------
# Page 3 - Product Recommendation
# ----------------------------------------------------------------------------
def submit_product():
    st.session_state["prod_query"] = st.session_state["prod_text"]


def use_product(name):
    st.session_state["prod_text"] = name
    st.session_state["prod_query"] = name


def recommendation():
    st.title("Product Recommender")
    data = load_recommender()
    if data is None:
        st.error("product_recommender.joblib was not found. Run the notebook first and keep the file "
                 "in the same folder as app.py.")
        return

    if "prod_text" not in st.session_state:
        st.session_state["prod_text"] = data["popular"][0]
    if "prod_query" not in st.session_state:
        st.session_state["prod_query"] = data["popular"][0]

    st.caption("Try one of the popular products, or enter any product name:")
    examples = data["popular"][:6]
    for start in range(0, len(examples), 3):
        cols = st.columns(3)
        for col, name in zip(cols, examples[start:start + 3]):
            col.button(name, on_click=use_product, args=(name,), key="product_" + name)

    st.text_input("Enter Product Name", key="prod_text", on_change=submit_product)
    st.button("Get Recommendations", type="primary", on_click=submit_product)

    query = st.session_state["prod_query"]
    if not query.strip():
        st.warning("Please enter a product name.")
        return
    idx = find_product(query, data)
    if idx is None:
        st.error("No matching product was found. Try another name, or one of the popular products above.")
        return

    matched = data["products"][idx]
    if matched != query.strip().upper():
        st.info(f"Showing results for the closest product: **{matched}**")

    recs = recommend(idx, data)
    left, right = st.columns([2.6, 1.4])
    with left:
        show_chart(product_map(data, idx, recs))
    with right:
        st.subheader("Recommended Products:")
        for rank, (i, score) in enumerate(recs, start=1):
            with st.container(border=True):
                st.markdown(f"**{rank}. {md_safe(data['products'][i])}**")
                st.progress(min(max(score, 0.0), 1.0), text=f"Similarity: {score:.2f}")


# ----------------------------------------------------------------------------
# Menu on the left
# ----------------------------------------------------------------------------
PAGE_HOME = st.Page(home, title="Home", icon="🏠", default=True)
PAGE_CLUSTERING = st.Page(clustering, title="Clustering", icon="🧩", url_path="clustering")
PAGE_RECOMMENDATION = st.Page(recommendation, title="Recommendation", icon="🛒", url_path="recommendation")
st.navigation([PAGE_HOME, PAGE_CLUSTERING, PAGE_RECOMMENDATION]).run()
