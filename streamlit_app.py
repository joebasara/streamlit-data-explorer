"""
FREE Streamlit Data Explorer (Pastel Theme)
Pages:
- Upload & Extract
- Summary
- Charts (Smart Mode)

Charts (Smart Mode) includes ONLY:
- Bar charts (✅ supports GROUPED bars when Color-by is selected)
- Line charts
- Pie charts
- Scatter charts (optional frequency/bubble mode + trendline)
- Histograms
- Word clouds

Also includes (inside Charts):
- Counts/Frequency section ("How many age=12?", "How many back pain?")
- Column Type Overrides UI (Auto / Integer / Numeric / Text) used by counts + charts

RUN:
pip install streamlit pandas openpyxl matplotlib numpy wordcloud
streamlit run streamlit_app.py
"""

import io
import re
from difflib import get_close_matches
from typing import List, Optional, Tuple, Dict

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

from wordcloud import WordCloud, STOPWORDS


# =========================
# GLOBAL PASTEL THEME (Matplotlib)
# =========================
PASTEL_COLORS = [
    "#6C8EBF",  # soft blue
    "#9FC5E8",  # light blue
    "#F6B26B",  # pastel orange
    "#E06666",  # soft red
    "#8E7CC3",  # lavender
    "#93C47D",  # soft green
    "#76A5AF",  # muted teal
]

plt.rcParams.update({
    "figure.facecolor": "#F5F6F7",
    "axes.facecolor": "#F5F6F7",
    "savefig.facecolor": "#F5F6F7",
    "axes.edgecolor": "#DDDDDD",
    "axes.labelcolor": "#444444",
    "text.color": "#333333",
    "xtick.color": "#666666",
    "ytick.color": "#666666",
    "grid.color": "#E3E6E8",
    "grid.linestyle": "-",
    "grid.linewidth": 0.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.spines.left": False,
    "axes.spines.bottom": False,
})


def pastel_color(i: int) -> str:
    return PASTEL_COLORS[i % len(PASTEL_COLORS)]


def apply_modern_finish(ax, title: str):
    ax.set_title(title, fontsize=16, weight="bold", pad=14)
    ax.grid(True, alpha=0.45)
    plt.tight_layout()


# =========================
# STREAMLIT PAGE SETUP
# =========================
st.set_page_config(page_title="Free Data Explorer (Pastel)", layout="wide")
st.title("📄 Free Data Explorer (Pastel Theme) — Extract + Smart Charts")


# =========================
# HELPERS
# =========================
def read_uploaded_file(uploaded_file) -> Tuple[Optional[Dict[str, pd.DataFrame]], Optional[pd.DataFrame], str]:
    """Return (sheets_dict_if_excel, df, message)."""
    name = uploaded_file.name.lower()
    data = uploaded_file.getvalue()

    try:
        if name.endswith((".xlsx", ".xls")):
            xls = pd.ExcelFile(io.BytesIO(data))
            sheets = {s: pd.read_excel(xls, sheet_name=s) for s in xls.sheet_names}
            first = sheets[xls.sheet_names[0]] if xls.sheet_names else None
            return sheets, first, f"Loaded Excel: {uploaded_file.name} | Sheets: {', '.join(xls.sheet_names)}"

        if name.endswith(".csv"):
            df = pd.read_csv(io.BytesIO(data))
            return None, df, f"Loaded CSV: {uploaded_file.name}"

        if name.endswith(".tsv"):
            df = pd.read_csv(io.BytesIO(data), sep="\t")
            return None, df, f"Loaded TSV: {uploaded_file.name}"

        if name.endswith(".json"):
            df = pd.read_json(io.BytesIO(data))
            return None, df, f"Loaded JSON: {uploaded_file.name}"

        df = pd.read_csv(io.BytesIO(data))
        return None, df, f"Loaded (best-effort CSV): {uploaded_file.name}"

    except Exception as e:
        return None, None, f"❌ Failed to read {uploaded_file.name}: {e}"


def normalize(s: str) -> str:
    return re.sub(r"\s+", " ", str(s)).strip().lower()


def resolve_columns(df: pd.DataFrame, requested: List[str], fuzzy: bool, cutoff: float = 0.6) -> List[str]:
    cols = list(df.columns)
    norm_to_real = {normalize(c): c for c in cols}

    resolved = []
    for r in requested:
        rn = normalize(r)
        if rn in norm_to_real:
            resolved.append(norm_to_real[rn])
            continue
        if fuzzy:
            options = list(norm_to_real.keys())
            match = get_close_matches(rn, options, n=1, cutoff=cutoff)
            resolved.append(norm_to_real[match[0]] if match else r)
        else:
            resolved.append(r)

    out, seen = [], set()
    for c in resolved:
        if c not in seen:
            out.append(c)
            seen.add(c)
    return out


def parse_int_list(s: str) -> List[int]:
    parts = re.split(r"[,\s]+", s.strip())
    return [int(p) for p in parts if p]


def parse_range(s: str) -> Optional[Tuple[int, int]]:
    m = re.match(r"^\s*(\d+)\s*[-:]\s*(\d+)\s*$", s)
    if not m:
        return None
    a, b = int(m.group(1)), int(m.group(2))
    return (a, b) if a <= b else (b, a)


def is_categorical(series: pd.Series, max_unique_abs: int = 30, max_unique_ratio: float = 0.2) -> bool:
    """
    Heuristic:
    - Mostly non-numeric => categorical
    - Low-cardinality numeric => categorical (codes 0/1/2 etc.)
    """
    if series is None:
        return True
    s = series.dropna()
    if len(s) == 0:
        return True

    s_num = pd.to_numeric(s, errors="coerce")
    numeric_ratio = s_num.notna().mean()

    if numeric_ratio < 0.8:
        return True

    nunique = s_num.nunique(dropna=True)
    if nunique <= max_unique_abs and (nunique / max(1, len(s_num))) <= max_unique_ratio:
        return True

    return False


def apply_type_overrides(df: pd.DataFrame, overrides: dict) -> pd.DataFrame:
    """
    overrides example:
      {"Age": "Integer", "Consultation": "Numeric", "Diagnosis": "Text"}
    """
    d = df.copy()
    for col, t in overrides.items():
        if col not in d.columns:
            continue

        if t == "Text":
            d[col] = d[col].astype(str)

        elif t == "Numeric":
            d[col] = pd.to_numeric(d[col], errors="coerce")

        elif t == "Integer":
            d[col] = pd.to_numeric(d[col], errors="coerce").round().astype("Int64")

        elif t == "Auto":
            pass

    return d


def numeric_candidates(df: pd.DataFrame) -> List[str]:
    out = []
    for c in df.columns:
        if pd.to_numeric(df[c], errors="coerce").notna().sum() > 0:
            out.append(c)
    return out


def find_binary_columns(df: pd.DataFrame) -> List[str]:
    out = []
    for c in df.columns:
        u = pd.Series(df[c].dropna().unique())
        if len(u) == 2:
            out.append(c)
    return out


def smart_recommend_chart(x_col: str, y_cols: List[str], df: pd.DataFrame) -> str:
    if not y_cols:
        return "Histogram"
    if x_col == "(index)":
        return "Line"
    if is_categorical(df[x_col]):
        return "Bar"
    if len(y_cols) == 1:
        return "Scatter"
    return "Line"


def make_grouped_count_table(df: pd.DataFrame, x_col: str, group_col: str) -> pd.DataFrame:
    """
    Returns a pivoted count table: rows=x_col, columns=group_col, values=count
    """
    g = df.groupby([x_col, group_col]).size().reset_index(name="count")
    pivot = g.pivot(index=x_col, columns=group_col, values="count").fillna(0)
    pivot = pivot.sort_index()
    return pivot


# =========================
# SIDEBAR NAV
# =========================
st.sidebar.header("Controls")
page = st.sidebar.radio("Go to", ["Upload & Extract", "Summary", "Charts (Smart Mode)"])

if "raw_df" not in st.session_state:
    st.session_state["raw_df"] = None
if "extracted_df" not in st.session_state:
    st.session_state["extracted_df"] = None
if "type_overrides" not in st.session_state:
    st.session_state["type_overrides"] = {}


# =========================
# UPLOAD & EXTRACT PAGE
# =========================
if page == "Upload & Extract":
    st.subheader("1) Upload data")

    uploads = st.file_uploader(
        "Upload one or more files (Excel/CSV/TSV/JSON)",
        type=["xlsx", "xls", "csv", "tsv", "json", "txt"],
        accept_multiple_files=True,
    )

    if not uploads:
        st.info("Upload at least one file to continue.")
        st.stop()

    merge_mode = st.radio("Multiple files:", ["Keep separate (choose one)", "Merge/append into one table"], horizontal=True)

    loaded_items = []
    for uf in uploads:
        sheets, df, msg = read_uploaded_file(uf)
        loaded_items.append((uf.name, sheets, df, msg))
        st.success(msg)

    chosen_df = None

    if merge_mode == "Keep separate (choose one)":
        chosen_name = st.selectbox("Choose which file to work on", [x[0] for x in loaded_items])
        item = next(x for x in loaded_items if x[0] == chosen_name)
        _, sheets, df, _ = item
        if df is None:
            st.error("Could not load this file.")
            st.stop()

        if sheets is not None:
            sheet_name = st.selectbox("Select sheet", list(sheets.keys()))
            chosen_df = sheets[sheet_name].copy()
        else:
            chosen_df = df.copy()

    else:
        frames = []
        for name, sheets, df, _ in loaded_items:
            if df is None:
                continue
            if sheets is not None:
                first_sheet = list(sheets.keys())[0]
                temp = sheets[first_sheet].copy()
            else:
                temp = df.copy()
            temp["SourceFile"] = name
            frames.append(temp)

        if not frames:
            st.error("No valid files could be merged.")
            st.stop()

        chosen_df = pd.concat(frames, ignore_index=True)

    st.session_state["raw_df"] = chosen_df

    with st.expander("Preview raw data"):
        st.dataframe(chosen_df.head(80), use_container_width=True)
        st.caption(f"Rows: {len(chosen_df):,} | Columns: {len(chosen_df.columns):,}")

    st.subheader("2) Extract rows / columns")

    df = st.session_state["raw_df"]
    c1, c2 = st.columns(2)

    with c1:
        st.markdown("### Columns")
        col_input = st.text_input(
            "Columns to keep (comma-separated). Leave blank = keep all.",
            placeholder="e.g. Gender, Age, Consultation, Diagnosis",
        )
        fuzzy_match = st.checkbox("Fuzzy match column names", value=True)
        fuzzy_cutoff = st.slider("Fuzzy strictness", 0.3, 0.95, 0.6, 0.05)

    with c2:
        st.markdown("### Rows")
        row_mode = st.radio(
            "Row selection",
            ["All rows", "By index list", "By index range", "By value match"],
            horizontal=True,
        )

        row_indices_str = ""
        row_range_str = ""
        match_col = None
        match_value = ""
        match_contains = True

        if row_mode == "By index list":
            row_indices_str = st.text_input("Row indices (0-based), e.g. 0, 1, 5, 10")
        elif row_mode == "By index range":
            row_range_str = st.text_input("Range (0-based inclusive), e.g. 10-50")
        elif row_mode == "By value match":
            match_col = st.selectbox("Match in column", list(df.columns))
            match_value = st.text_input("Value to match")
            match_contains = st.checkbox("Contains (substring) match", value=True)

    if st.button("✅ Extract", type="primary"):
        extracted = df.copy()

        # Columns filter
        if col_input.strip():
            requested = [x.strip() for x in col_input.split(",") if x.strip()]
            resolved = resolve_columns(extracted, requested, fuzzy_match, cutoff=fuzzy_cutoff)
            missing = [c for c in resolved if c not in extracted.columns]
            if missing:
                st.warning(f"Not found: {missing}")
            keep = [c for c in resolved if c in extracted.columns]
            if keep:
                extracted = extracted[keep]

        # Rows filter
        try:
            if row_mode == "By index list":
                idxs = parse_int_list(row_indices_str) if row_indices_str.strip() else []
                if idxs:
                    extracted = extracted.iloc[idxs]
            elif row_mode == "By index range":
                r = parse_range(row_range_str)
                if r:
                    a, b = r
                    extracted = extracted.iloc[a : b + 1]
            elif row_mode == "By value match":
                if match_value.strip():
                    s = extracted[match_col].astype(str)
                    mask = s.str.contains(match_value, case=False, na=False) if match_contains else (s.str.lower() == match_value.lower())
                    extracted = extracted.loc[mask]
        except Exception as e:
            st.error(f"Row filter error: {e}")

        extracted = extracted.reset_index(drop=True)
        st.session_state["extracted_df"] = extracted
        st.success("Extracted dataset saved ✅")

    extracted_df = st.session_state.get("extracted_df")
    if extracted_df is not None:
        st.markdown("### Extracted preview")
        st.dataframe(extracted_df.head(200), use_container_width=True)
        st.caption(f"Extracted Rows: {len(extracted_df):,} | Columns: {len(extracted_df.columns):,}")

        csv = extracted_df.to_csv(index=False).encode("utf-8")
        st.download_button("⬇ Download extracted CSV", csv, "extracted_data.csv", "text/csv")


# =========================
# COMMON: require extracted_df
# =========================
def require_extracted() -> pd.DataFrame:
    edf = st.session_state.get("extracted_df")
    if edf is None or len(edf) == 0:
        st.warning("Go to **Upload & Extract** and click **Extract** first.")
        st.stop()
    return edf


# =========================
# SUMMARY PAGE
# =========================
if page == "Summary":
    extracted_df = require_extracted()
    st.subheader("📊 Summary")

    c1, c2 = st.columns([1, 1])
    with c1:
        st.markdown("### Missing values")
        miss = extracted_df.isna().sum().sort_values(ascending=False)
        st.dataframe(miss.to_frame("missing_count"), use_container_width=True)

    with c2:
        st.markdown("### Shape")
        st.write(f"Rows: **{len(extracted_df):,}**")
        st.write(f"Columns: **{len(extracted_df.columns):,}**")

    st.markdown("### Numeric summary (describe)")
    num_cols = numeric_candidates(extracted_df)
    if num_cols:
        st.dataframe(extracted_df[num_cols].apply(pd.to_numeric, errors="coerce").describe(), use_container_width=True)
    else:
        st.info("No numeric-like columns found.")

    st.markdown("### Categorical value counts (top 20 each)")
    obj_cols = [c for c in extracted_df.columns if extracted_df[c].dtype == "object"]
    if not obj_cols:
        st.info("No object/text columns detected.")
    else:
        for c in obj_cols:
            with st.expander(f"{c} (value counts)"):
                st.dataframe(extracted_df[c].value_counts(dropna=False).head(20).to_frame("count"))


# =========================
# CHARTS (SMART MODE) PAGE
# =========================
if page == "Charts (Smart Mode)":
    extracted_df = require_extracted()
    st.subheader("📈 Charts (Smart Mode)")

    cols = list(extracted_df.columns)

    # ---- Column Type Overrides ----
    st.markdown("## 🧩 Column Type Overrides (Optional)")
    type_options = ["Auto", "Integer", "Numeric", "Text"]

    with st.expander("Set column types (used by counts + charts)"):
        btn1, btn2, btn3 = st.columns(3)
        with btn1:
            if st.button("Set all to Auto"):
                st.session_state["type_overrides"] = {}
        with btn2:
            if st.button("Guess: Numeric where possible"):
                guessed = {}
                for c in cols:
                    ok = pd.to_numeric(extracted_df[c], errors="coerce").notna().mean()
                    guessed[c] = "Numeric" if ok >= 0.8 else "Auto"
                st.session_state["type_overrides"] = guessed
        with btn3:
            if st.button("Guess: Text for object columns"):
                guessed = dict(st.session_state["type_overrides"])
                for c in cols:
                    if extracted_df[c].dtype == "object":
                        guessed[c] = "Text"
                st.session_state["type_overrides"] = guessed

        overrides = dict(st.session_state["type_overrides"])
        for c in cols:
            current = overrides.get(c, "Auto")
            overrides[c] = st.selectbox(c, type_options, index=type_options.index(current), key=f"type_{c}")
        st.session_state["type_overrides"] = overrides

    typed_df = apply_type_overrides(extracted_df, st.session_state["type_overrides"])

    # ---- Counts / Frequency section ----
    st.markdown("## 🔢 Counts / Frequency (How many...)")
    with st.expander("Count occurrences in a column", expanded=True):
        count_col = st.selectbox("Column to count", cols, key="count_col")
        top_k = st.slider("Show top K", 5, 100, 20, key="count_topk")
        dropna = st.checkbox("Drop missing (NaN)", value=False, key="count_dropna")

        series = typed_df[count_col]
        vc = series.value_counts(dropna=dropna).reset_index()
        vc.columns = [count_col, "count"]

        st.dataframe(vc.head(top_k), use_container_width=True)

        fig, ax = plt.subplots(figsize=(9, 5))
        show = vc.head(top_k).copy()
        labels = show[count_col].astype(str).tolist()
        counts = show["count"].to_numpy()

        ax.bar(labels, counts, color=pastel_color(0), edgecolor="white", linewidth=1)
        ax.set_ylabel("count")
        ax.set_xlabel(count_col)
        ax.set_xticklabels(labels, rotation=45, ha="right")
        apply_modern_finish(ax, f"Top {top_k} counts for {count_col}")
        st.pyplot(fig)

        st.download_button(
            "⬇ Download counts CSV",
            vc.to_csv(index=False).encode("utf-8"),
            f"counts_{count_col}.csv",
            "text/csv",
        )

    # ---- Smart Charts section ----
    st.markdown("## 📊 Smart Charts")

    chart_type = st.selectbox(
        "Chart type",
        ["Auto (recommended)", "Bar", "Line", "Pie", "Scatter", "Histogram", "Word Cloud"],
        key="chart_type",
    )

    num_cols = [c for c in cols if pd.to_numeric(typed_df[c], errors="coerce").notna().sum() > 0]

    x_col = None
    y_cols: List[str] = []
    title = st.text_input("Chart title", value="Smart Chart", key="chart_title")

    # Color grouping (any column, but grouped bars works best for a few categories)
    color_col = st.selectbox("Optional: Group/Color by column", ["None"] + cols, key="color_by")
    if color_col == "None":
        color_col = None

    if chart_type in ["Auto (recommended)", "Bar", "Line", "Scatter"]:
        x_col = st.selectbox("X column", ["(index)"] + cols, key="x_col")
        if num_cols:
            y_cols = st.multiselect("Y column(s)", num_cols, default=num_cols[:1], key="y_cols")
        else:
            st.warning("No numeric columns detected. Some charts may not work.")

    if chart_type == "Histogram":
        if not num_cols:
            st.error("Histogram needs at least one numeric column.")
        else:
            hist_col = st.selectbox("Histogram column", num_cols, key="hist_col")
            bins = st.slider("Bins", 5, 100, 20, key="hist_bins")

    if chart_type == "Pie":
        pie_col = st.selectbox("Category column for pie slices", cols, key="pie_col")
        pie_topk = st.slider("Max slices (top K + 'Other')", 3, 20, 8, key="pie_topk")
        pie_dropna = st.checkbox("Drop missing (NaN)", value=True, key="pie_dropna")

    if chart_type == "Word Cloud":
        wc_col = st.selectbox("Text column for Word Cloud", cols, key="wc_col")
        wc_max_words = st.slider("Max words", 50, 500, 200, key="wc_max_words")

    trendline = False
    freq_mode = False
    if chart_type in ["Auto (recommended)", "Scatter"]:
        st.caption("Scatter tips: Use Frequency mode if the plot looks like a blob.")
        freq_mode = st.checkbox("Frequency mode (bubble size = count)", value=True, key="scatter_freq")
        trendline = st.checkbox("Overlay trendline per group (numeric X only)", value=False, key="scatter_trend")

    # Decide final chart if Auto
    if chart_type == "Auto (recommended)":
        if x_col is None:
            st.warning("Pick X and Y first.")
        else:
            chart_type_final = smart_recommend_chart(x_col, y_cols, typed_df)
            st.info(f"Recommended chart: **{chart_type_final}**")
    else:
        chart_type_final = chart_type

    # Grouped bar toggle (only meaningful for Bar charts when color_col exists)
    grouped_bar_mode = False
    stacked_bar_mode = False
    if chart_type_final == "Bar" and color_col and x_col and x_col != "(index)":
        st.markdown("### Bar grouping")
        grouped_bar_mode = st.checkbox("Grouped bars (side-by-side) by Group/Color column", value=True, key="grouped_bar")
        stacked_bar_mode = st.checkbox("Stacked bars (optional)", value=False, key="stacked_bar")
        if stacked_bar_mode:
            grouped_bar_mode = False

    plot_area = st.empty()

    if st.button("📈 Generate chart", type="primary"):
        fig, ax = plt.subplots(figsize=(9, 5.2))

        try:
            # =========================
            # BAR
            # =========================
            if chart_type_final == "Bar":
                if x_col is None or x_col == "(index)":
                    st.error("For Bar charts, pick a real categorical X column (not (index)).")
                    st.stop()

                x_is_cat = True  # bar assumes categories for the medical use case

                # If user chose grouped bar mode, we count rows per (X, Group)
                if color_col and grouped_bar_mode:
                    # Count table: rows=X, columns=Group, values=count
                    pivot = make_grouped_count_table(typed_df, x_col, color_col)

                    st.caption("Grouped bar uses COUNT of rows per category (X) and group (Color).")

                    # Prepare plotting positions
                    x_labels = pivot.index.astype(str).tolist()
                    group_labels = [str(c) for c in pivot.columns.tolist()]
                    x_idx = np.arange(len(x_labels))
                    n_groups = len(group_labels)
                    width = 0.8 / max(1, n_groups)

                    for gi, gname in enumerate(group_labels):
                        heights = pivot[gname].to_numpy()
                        ax.bar(
                            x_idx + gi * width,
                            heights,
                            width=width,
                            color=pastel_color(gi),
                            edgecolor="white",
                            linewidth=1,
                            label=gname,
                        )

                    ax.set_xticks(x_idx + (n_groups - 1) * width / 2)
                    ax.set_xticklabels(x_labels, rotation=45, ha="right")
                    ax.set_xlabel(x_col)
                    ax.set_ylabel("count")
                    ax.legend(frameon=False, title=color_col)

                    apply_modern_finish(ax, title)
                    plot_area.pyplot(fig, clear_figure=False)

                    # Also show the count table for clarity
                    with st.expander("View count table used for the grouped bars"):
                        st.dataframe(pivot.reset_index().rename(columns={x_col: x_col}), use_container_width=True)

                elif color_col and stacked_bar_mode:
                    pivot = make_grouped_count_table(typed_df, x_col, color_col)
                    x_labels = pivot.index.astype(str).tolist()
                    group_labels = [str(c) for c in pivot.columns.tolist()]
                    x_idx = np.arange(len(x_labels))

                    bottom = np.zeros(len(x_labels), dtype=float)
                    for gi, gname in enumerate(group_labels):
                        heights = pivot[gname].to_numpy()
                        ax.bar(
                            x_idx,
                            heights,
                            bottom=bottom,
                            color=pastel_color(gi),
                            edgecolor="white",
                            linewidth=1,
                            label=gname,
                        )
                        bottom += heights

                    ax.set_xticks(x_idx)
                    ax.set_xticklabels(x_labels, rotation=45, ha="right")
                    ax.set_xlabel(x_col)
                    ax.set_ylabel("count")
                    ax.legend(frameon=False, title=color_col)

                    apply_modern_finish(ax, title)
                    plot_area.pyplot(fig, clear_figure=False)

                    with st.expander("View count table used for the stacked bars"):
                        st.dataframe(pivot.reset_index(), use_container_width=True)

                else:
                    # No group: either count categories, or aggregate numeric Y
                    agg = st.selectbox("Aggregate by", ["count", "mean", "sum", "median", "min", "max"], index=0, key="bar_agg")

                    if agg == "count":
                        grouped = typed_df.groupby(x_col).size().reset_index(name="count")
                        grouped[x_col] = grouped[x_col].astype(str)
                        ax.bar(grouped[x_col], grouped["count"], color=pastel_color(0), edgecolor="white", linewidth=1)
                        ax.set_ylabel("count")
                    else:
                        if not y_cols:
                            st.error("Pick a numeric Y column to aggregate (mean/sum/etc).")
                            st.stop()
                        temp = typed_df.copy()
                        for y in y_cols:
                            temp[y] = pd.to_numeric(temp[y], errors="coerce")
                        grouped = temp.groupby(x_col)[y_cols].agg(agg).reset_index()
                        xcats = grouped[x_col].astype(str)
                        xidx = np.arange(len(xcats))

                        if len(y_cols) == 1:
                            ax.bar(xcats, grouped[y_cols[0]].to_numpy(), color=pastel_color(0), edgecolor="white", linewidth=1)
                            ax.set_ylabel(f"{agg}({y_cols[0]})")
                        else:
                            width = 0.8 / len(y_cols)
                            for i, y in enumerate(y_cols):
                                ax.bar(xidx + i * width, grouped[y].to_numpy(), width=width,
                                       color=pastel_color(i), edgecolor="white", linewidth=1, label=y)
                            ax.set_xticks(xidx + (len(y_cols) - 1) * width / 2)
                            ax.set_xticklabels(xcats, rotation=45, ha="right")
                            ax.legend(frameon=False)
                            ax.set_ylabel(agg)

                    ax.set_xlabel(x_col)
                    apply_modern_finish(ax, title)
                    plot_area.pyplot(fig, clear_figure=False)

            # =========================
            # LINE
            # =========================
            elif chart_type_final == "Line":
                if x_col is None or not y_cols:
                    st.error("Line chart needs X and at least 1 Y.")
                    st.stop()

                temp = typed_df.copy()

                if x_col == "(index)":
                    xvals = np.arange(len(temp))
                else:
                    if is_categorical(temp[x_col]):
                        agg = st.selectbox("Categorical X line uses aggregation", ["mean", "sum", "median", "min", "max"], index=0, key="line_agg")
                        for y in y_cols:
                            temp[y] = pd.to_numeric(temp[y], errors="coerce")
                        grouped = temp.groupby(x_col)[y_cols].agg(agg).reset_index()
                        xvals = grouped[x_col].astype(str).to_numpy()
                        for i, y in enumerate(y_cols):
                            ax.plot(xvals, grouped[y].to_numpy(), marker="o", linewidth=2.2, color=pastel_color(i), label=y)
                        ax.set_xlabel(x_col)
                        ax.set_ylabel("value")
                        if len(y_cols) > 1:
                            ax.legend(frameon=False)
                        apply_modern_finish(ax, title)
                        plot_area.pyplot(fig, clear_figure=False)
                        st.session_state["last_fig"] = fig
                        st.stop()

                    temp[x_col] = pd.to_numeric(temp[x_col], errors="coerce")
                    temp = temp.dropna(subset=[x_col])
                    temp = temp.sort_values(by=x_col)
                    xvals = temp[x_col].to_numpy()

                for y in y_cols:
                    temp[y] = pd.to_numeric(temp[y], errors="coerce")

                for i, y in enumerate(y_cols):
                    ax.plot(xvals, temp[y].to_numpy(), linewidth=2.2, color=pastel_color(i), label=y)

                ax.set_xlabel("index" if x_col == "(index)" else x_col)
                ax.set_ylabel("value")
                if len(y_cols) > 1:
                    ax.legend(frameon=False)

                apply_modern_finish(ax, title)
                plot_area.pyplot(fig, clear_figure=False)

            # =========================
            # PIE (counts)
            # =========================
            elif chart_type_final == "Pie":
                s = typed_df[pie_col]
                vc = s.value_counts(dropna=pie_dropna)
                if vc.empty:
                    st.error("No data to plot for pie.")
                    st.stop()

                if len(vc) > pie_topk:
                    top = vc.head(pie_topk)
                    other = vc.iloc[pie_topk:].sum()
                    vc = pd.concat([top, pd.Series({"Other": other})])

                labels = vc.index.astype(str).tolist()
                sizes = vc.values.tolist()
                colors = [pastel_color(i) for i in range(len(labels))]

                ax.pie(sizes, labels=labels, colors=colors, autopct="%1.1f%%", startangle=90)
                ax.axis("equal")
                apply_modern_finish(ax, title)
                plot_area.pyplot(fig, clear_figure=False)

            # =========================
            # HISTOGRAM
            # =========================
            elif chart_type_final == "Histogram":
                vals = pd.to_numeric(typed_df[hist_col], errors="coerce").dropna()
                if vals.empty:
                    st.error("Histogram column has no numeric values.")
                    st.stop()
                ax.hist(vals.to_numpy(), bins=bins, color=pastel_color(0), edgecolor="white", linewidth=1)
                ax.set_xlabel(hist_col)
                ax.set_ylabel("count")
                apply_modern_finish(ax, title)
                plot_area.pyplot(fig, clear_figure=False)

            # =========================
            # WORD CLOUD
            # =========================
            elif chart_type_final == "Word Cloud":
                text = typed_df[wc_col].dropna().astype(str).str.cat(sep=" ")
                if not text.strip():
                    st.error("Selected column has no text.")
                    st.stop()

                wc = WordCloud(
                    width=1200,
                    height=650,
                    background_color="#F5F6F7",
                    stopwords=set(STOPWORDS),
                    max_words=wc_max_words,
                    collocations=False,
                ).generate(text)

                ax.imshow(wc, interpolation="bilinear")
                ax.axis("off")
                ax.set_title(title, fontsize=16, weight="bold", pad=14)
                plt.tight_layout()
                plot_area.pyplot(fig, clear_figure=False)

            # =========================
            # SCATTER (optional frequency/bubble + trendline)
            # =========================
            elif chart_type_final == "Scatter":
                if x_col is None or not y_cols:
                    st.error("Scatter needs X and 1 Y.")
                    st.stop()

                y = y_cols[0]
                temp = typed_df.copy()

                if x_col == "(index)":
                    temp["_x"] = np.arange(len(temp)).astype(float)
                else:
                    temp["_x"] = pd.to_numeric(temp[x_col], errors="coerce")

                temp["_y"] = pd.to_numeric(temp[y], errors="coerce")
                temp = temp.dropna(subset=["_x", "_y"])

                if temp.empty:
                    st.error("No numeric data points to scatter.")
                    st.stop()

                def scatter_points(xs, ys, label, color, sizes=None):
                    if sizes is None:
                        ax.scatter(xs, ys, s=22, alpha=0.28, color=color, edgecolors="none", label=label)
                    else:
                        ax.scatter(xs, ys, s=sizes, alpha=0.55, color=color, edgecolors="white", linewidth=0.6, label=label)

                if freq_mode:
                    if color_col:
                        grp = temp.groupby([color_col, "_x", "_y"]).size().reset_index(name="count")
                        for i, gval in enumerate(grp[color_col].astype(str).unique()):
                            sub = grp[grp[color_col].astype(str) == gval]
                            sizes = 18 + (sub["count"].to_numpy() ** 0.7) * 18
                            c = pastel_color(i)
                            scatter_points(sub["_x"].to_numpy(), sub["_y"].to_numpy(), gval, c, sizes=sizes)

                            if trendline and x_col != "(index)":
                                xs = sub["_x"].to_numpy().astype(float)
                                ys = sub["_y"].to_numpy().astype(float)
                                if len(xs) >= 2 and np.isfinite(xs).all() and np.isfinite(ys).all():
                                    m, b = np.polyfit(xs, ys, 1)
                                    xline = np.linspace(xs.min(), xs.max(), 100)
                                    ax.plot(xline, m * xline + b, linewidth=2.2, color=c, alpha=0.9)

                        ax.legend(frameon=False, title=color_col)
                    else:
                        grp = temp.groupby(["_x", "_y"]).size().reset_index(name="count")
                        sizes = 18 + (grp["count"].to_numpy() ** 0.7) * 18
                        scatter_points(grp["_x"].to_numpy(), grp["_y"].to_numpy(), None, pastel_color(0), sizes=sizes)

                        if trendline and x_col != "(index)":
                            xs = grp["_x"].to_numpy().astype(float)
                            ys = grp["_y"].to_numpy().astype(float)
                            if len(xs) >= 2 and np.isfinite(xs).all() and np.isfinite(ys).all():
                                m, b = np.polyfit(xs, ys, 1)
                                xline = np.linspace(xs.min(), xs.max(), 100)
                                ax.plot(xline, m * xline + b, linewidth=2.2, color=pastel_color(0), alpha=0.9)
                else:
                    if color_col:
                        for i, gval in enumerate(temp[color_col].dropna().astype(str).unique()):
                            sub = temp[temp[color_col].astype(str) == gval]
                            c = pastel_color(i)
                            scatter_points(sub["_x"].to_numpy(), sub["_y"].to_numpy(), gval, c, sizes=None)

                            if trendline and x_col != "(index)":
                                xs = sub["_x"].to_numpy().astype(float)
                                ys = sub["_y"].to_numpy().astype(float)
                                if len(xs) >= 2 and np.isfinite(xs).all() and np.isfinite(ys).all():
                                    m, b = np.polyfit(xs, ys, 1)
                                    xline = np.linspace(xs.min(), xs.max(), 100)
                                    ax.plot(xline, m * xline + b, linewidth=2.2, color=c, alpha=0.9)

                        ax.legend(frameon=False, title=color_col)
                    else:
                        scatter_points(temp["_x"].to_numpy(), temp["_y"].to_numpy(), None, pastel_color(0), sizes=None)

                        if trendline and x_col != "(index)":
                            xs = temp["_x"].to_numpy().astype(float)
                            ys = temp["_y"].to_numpy().astype(float)
                            if len(xs) >= 2 and np.isfinite(xs).all() and np.isfinite(ys).all():
                                m, b = np.polyfit(xs, ys, 1)
                                xline = np.linspace(xs.min(), xs.max(), 100)
                                ax.plot(xline, m * xline + b, linewidth=2.2, color=pastel_color(0), alpha=0.9)

                ax.set_xlabel("index" if x_col == "(index)" else x_col)
                ax.set_ylabel(y)
                apply_modern_finish(ax, title)
                plot_area.pyplot(fig, clear_figure=False)

            else:
                st.error(f"Unknown chart type: {chart_type_final}")

            st.session_state["last_fig"] = fig

        except Exception as e:
            st.exception(e)

    if "last_fig" in st.session_state:
        plot_area.pyplot(st.session_state["last_fig"], clear_figure=False)