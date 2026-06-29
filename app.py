# ==============================================================
# CHICAGO CRIME ANALYTICS DASHBOARD - STREAMLIT APP
# UC1: Data Pipeline | UC2: EDA | UC3: Stats | UC4: SQL Reporting
# ==============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
import streamlit as st
from sqlalchemy import create_engine, text

# ==============================================================
# PAGE CONFIG
# ==============================================================
st.set_page_config(
    page_title="Chicago Crime Analytics Dashboard",
    page_icon="🚔",
    layout="wide"
)

# ==============================================================
# CUSTOM CSS
# ==============================================================
st.markdown("""
<style>
    .main-header {
        background: linear-gradient(135deg, #1a1a2e, #0f3460);
        color: white;
        padding: 28px 30px;
        border-radius: 12px;
        margin-bottom: 25px;
    }
    .main-header h1 { color: white; margin: 0; font-size: 1.8rem; }
    .main-header p  { color: #a0aec0; margin: 6px 0 0; font-size: 0.9rem; }

    .stat-card {
        background: white;
        border-radius: 12px;
        padding: 18px;
        text-align: center;
        box-shadow: 0 2px 10px rgba(0,0,0,0.08);
        margin-bottom: 15px;
    }
    .stat-label {
        font-size: 0.75rem;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #718096;
        margin-bottom: 6px;
    }
    .stat-value { font-size: 1.9rem; font-weight: 700; margin: 0; }

    .section-title {
        font-size: 1.05rem;
        font-weight: 700;
        color: #2d3748;
        border-bottom: 2px solid #e2e8f0;
        padding-bottom: 8px;
        margin: 10px 0 18px;
    }
    .footer {
        text-align: center;
        color: #718096;
        font-size: 0.82rem;
        margin-top: 40px;
        padding: 20px;
        border-top: 1px solid #e2e8f0;
    }
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
</style>
""", unsafe_allow_html=True)

# ==============================================================
# DATABASE & DATA LOAD
# ==============================================================
@st.cache_resource
def get_engine():
    return create_engine("sqlite:///chicago_dw.db")

@st.cache_data
def load_data():
    engine = get_engine()
    df = pd.read_sql("SELECT * FROM chicago_crime", engine)

    # Fix arrest column (matches UC1/UC2/UC3 handling)
    if df["arrest"].dtype == object:
        df["arrest"] = df["arrest"].astype(str).str.upper().map({"TRUE": 1, "FALSE": 0, "1": 1, "0": 0})
    df["arrest"] = pd.to_numeric(df["arrest"], errors="coerce").fillna(0).astype(int)

    # Fix domestic column
    if df["domestic"].dtype == object:
        df["domestic"] = df["domestic"].astype(str).str.upper().map({"TRUE": 1, "FALSE": 0, "1": 1, "0": 0})
    df["domestic"] = pd.to_numeric(df["domestic"], errors="coerce").fillna(0).astype(int)

    # Engineered columns — already in DB from UC1 but ensure they exist
    if "month" not in df.columns:
        df["month"] = pd.to_datetime(df["date"], errors="coerce").dt.month
    if "hour" not in df.columns:
        df["hour"] = pd.to_datetime(df["date"], errors="coerce").dt.hour
    if "day_of_week" not in df.columns:
        df["day_of_week"] = pd.to_datetime(df["date"], errors="coerce").dt.day_name()
    if "year" not in df.columns:
        df["year"] = pd.to_datetime(df["date"], errors="coerce").dt.year

    return df

@st.cache_data
def load_communities():
    return pd.read_sql("SELECT * FROM city_community", get_engine())

df          = load_data()
communities = load_communities()
engine      = get_engine()

# ==============================================================
# HEADER
# ==============================================================
st.markdown("""
<div class="main-header">
    <h1>🚔 Chicago Crime Analytics Dashboard</h1>
    <p>Accenture Python Full Stack Capstone Project &nbsp;|&nbsp; Chicago Crime Data 2012–2016</p>
</div>
""", unsafe_allow_html=True)

# ==============================================================
# STAT CARDS
# ==============================================================
c1, c2, c3, c4 = st.columns(4)
with c1:
    st.markdown(f"""<div class="stat-card">
        <div class="stat-label">Total Crimes</div>
        <div class="stat-value" style="color:#3182ce;">{len(df):,}</div>
    </div>""", unsafe_allow_html=True)
with c2:
    st.markdown(f"""<div class="stat-card">
        <div class="stat-label">Crime Types</div>
        <div class="stat-value" style="color:#38a169;">{df['primary_type'].nunique()}</div>
    </div>""", unsafe_allow_html=True)
with c3:
    st.markdown(f"""<div class="stat-card">
        <div class="stat-label">Community Areas</div>
        <div class="stat-value" style="color:#e53e3e;">{df['community_code'].nunique()}</div>
    </div>""", unsafe_allow_html=True)
with c4:
    year_range = f"{int(df['year'].min())}–{int(df['year'].max())}"
    st.markdown(f"""<div class="stat-card">
        <div class="stat-label">Years Covered</div>
        <div class="stat-value" style="color:#d69e2e; font-size:1.4rem;">{year_range}</div>
    </div>""", unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ==============================================================
# SIDEBAR NAVIGATION
# ==============================================================
st.sidebar.title("📂 Navigation")
section = st.sidebar.radio("Go to section", [
    "🗄 Data Pipeline",
    "📊 Crime Overview",
    "🚔 Crime Categories",
    "🏙 Community Analysis",
    "⏰ Time Patterns",
    "📈 Statistical Analysis",
    "🔍 Crime Filter"
])

st.sidebar.markdown("---")
st.sidebar.markdown(f"**Total Records:** {len(df):,}")
st.sidebar.markdown(f"**Arrest Rate:** {df['arrest'].mean()*100:.1f}%")
st.sidebar.markdown(f"**Domestic Rate:** {df['domestic'].mean()*100:.1f}%")

# ==============================================================
# UC1 : DATA PIPELINE FUNCTION
# ==============================================================
def run_pipeline(crime_file, log):
    import os

    log.info("📥 Step 1 — Loading CSV files...")

    if not os.path.exists(crime_file):
        log.error(f"❌ File not found: {crime_file}")
        return False

    df_raw = pd.read_csv(crime_file)
    log.success(f"✅ Loaded {len(df_raw):,} rows, {df_raw.shape[1]} columns from crime CSV.")

    # --- TASK 2 : CLEAN ---
    log.info("🧹 Step 2 — Cleaning data...")
    df_raw["date"] = pd.to_datetime(df_raw["date"], errors="coerce")
    before = len(df_raw)
    df_raw.drop_duplicates(inplace=True)
    log.info(f"   Removed {before - len(df_raw)} duplicate rows.")

    categorical_columns = ["case_number","block","iucr_code","location_desc",
                           "fbi_code","primary_type","description"]
    for col in categorical_columns:
        if col in df_raw.columns:
            df_raw[col] = df_raw[col].astype(str).str.strip().str.upper()
            df_raw[col] = df_raw[col].replace("NAN", "UNKNOWN").fillna("UNKNOWN")

    for col in df_raw.select_dtypes(include=np.number).columns:
        df_raw[col] = df_raw[col].fillna(df_raw[col].median())

    missing_pct = (df_raw.isnull().sum() / len(df_raw) * 100).round(2)
    log.info(f"   Max missing % after cleaning: {missing_pct.max():.2f}%")
    log.success("✅ Data cleaned successfully.")

    # --- TASK 3 : FEATURE ENGINEERING ---
    log.info("⚙️  Step 3 — Generating features...")
    df_raw["year"]       = df_raw["date"].dt.year
    df_raw["hour"]       = df_raw["date"].dt.hour
    df_raw["month"]      = df_raw["date"].dt.month
    df_raw["day_of_week"]= df_raw["date"].dt.day_name()
    df_raw["time"]       = df_raw["date"].dt.strftime("%H:%M:%S")
    df_raw["date"]       = df_raw["date"].dt.strftime("%Y-%m-%d")
    log.success("✅ Features generated: year, month, hour, day_of_week, time.")

    # --- TASK 4 : NUMPY ANALYSIS ---
    log.info("📊 Step 4 — NumPy missing value analysis...")
    missing_df = pd.DataFrame({
        "Column": df_raw.columns,
        "Missing %": np.round((df_raw.isnull().sum() / len(df_raw)) * 100, 2).values
    })
    non_zero = missing_df[missing_df["Missing %"] > 0]
    if non_zero.empty:
        log.info("   No missing values remaining.")
    else:
        log.info(f"   {len(non_zero)} column(s) still have missing values.")

    # --- TASK 5 : INSERT TO SQLITE ---
    log.info("💾 Step 5 — Inserting into SQLite...")

    support_files = {
        "chicago_city_community.csv":   "city_community",
        "chicago_district_ps_info.csv": "district_ps_info",
        "iucr_codes.csv":               "iucr_codes",
        "chicago_police_beat_info.csv": "police_beat_info",
        "chicago_ward_offices.csv":     "ward_office"
    }

    support_frames = {}
    for fname, tname in support_files.items():
        if os.path.exists(fname):
            frame = pd.read_csv(fname)
            frame.columns = frame.columns.str.strip().str.lower()
            support_frames[tname] = frame
            log.info(f"   Loaded {fname} → {tname}")
        else:
            log.warning(f"   ⚠️ {fname} not found — skipping {tname}")

    df_raw.columns = df_raw.columns.str.strip().str.lower()
    eng = get_engine()

    with eng.begin() as conn:
        for table in ["chicago_crime","city_community","district_ps_info",
                      "iucr_codes","police_beat_info","ward_office"]:
            conn.execute(text(f"DROP TABLE IF EXISTS {table}"))

        conn.execute(text("""CREATE TABLE city_community(
            community_code INTEGER PRIMARY KEY, community_name TEXT,
            population INTEGER, area_sqmile REAL, area_sqkm REAL,
            density_per_sqmi REAL, density_per_sqkm REAL)"""))

        conn.execute(text("""CREATE TABLE district_ps_info(
            district_code INTEGER PRIMARY KEY, district_name TEXT,
            address TEXT, city TEXT, state TEXT, zip TEXT,
            website TEXT, phone TEXT, fax TEXT, tty TEXT,
            x_coordinate REAL, y_coordinate REAL,
            latitude REAL, longitude REAL, location TEXT)"""))

        conn.execute(text("""CREATE TABLE iucr_codes(
            iucr_code TEXT PRIMARY KEY, primary_type TEXT,
            description TEXT, index_code TEXT)"""))

        conn.execute(text("""CREATE TABLE police_beat_info(
            beat_num INTEGER PRIMARY KEY,
            district INTEGER, sector TEXT, beat TEXT)"""))

        conn.execute(text("""CREATE TABLE ward_office(
            ward_no INTEGER PRIMARY KEY, alderman TEXT,
            address TEXT, city TEXT, state TEXT, zipcode TEXT,
            ward_phone TEXT, ward_fax TEXT, email TEXT,
            website TEXT, location TEXT, city_hall_address TEXT,
            city_hall_city TEXT, city_hall_state TEXT,
            city_hall_zipcode TEXT, city_hall_phone TEXT)"""))

        conn.execute(text("""CREATE TABLE chicago_crime(
            id INTEGER PRIMARY KEY, case_number TEXT,
            date TEXT, time TEXT, block TEXT, iucr_code TEXT,
            primary_type TEXT, description TEXT, location_desc TEXT,
            arrest BOOLEAN, domestic BOOLEAN, beat_num INTEGER,
            district_code INTEGER, ward_no INTEGER, community_code INTEGER,
            fbi_code TEXT, x_coordinate REAL, y_coordinate REAL,
            year INTEGER, date_of_update DATETIME,
            latitude REAL, longitude REAL, location TEXT,
            month INTEGER, day_of_week TEXT, hour INTEGER,
            FOREIGN KEY (community_code) REFERENCES city_community(community_code),
            FOREIGN KEY (district_code) REFERENCES district_ps_info(district_code),
            FOREIGN KEY (iucr_code) REFERENCES iucr_codes(iucr_code),
            FOREIGN KEY (beat_num) REFERENCES police_beat_info(beat_num),
            FOREIGN KEY (ward_no) REFERENCES ward_office(ward_no))"""))

    for tname, frame in support_frames.items():
        frame.to_sql(tname, eng, if_exists="append", index=False)
        log.info(f"   ✅ Inserted {len(frame):,} rows → {tname}")

    df_raw.to_sql("chicago_crime", eng, if_exists="append", index=False)
    log.success(f"✅ Inserted {len(df_raw):,} rows → chicago_crime")

    # UC4 summary tables & views
    log.info("📋 Step 6 — Creating UC4 summary tables and views...")
    with eng.begin() as conn:
        for t in ["summary_crime_year","summary_crime_category","summary_arrest_year"]:
            conn.execute(text(f"DROP TABLE IF EXISTS {t}"))
        conn.execute(text("""CREATE TABLE summary_crime_year AS
            SELECT year, COUNT(*) AS total_crimes
            FROM chicago_crime GROUP BY year ORDER BY year"""))
        conn.execute(text("""CREATE TABLE summary_crime_category AS
            SELECT primary_type, COUNT(*) AS total_crimes
            FROM chicago_crime GROUP BY primary_type ORDER BY total_crimes DESC"""))
        conn.execute(text("""CREATE TABLE summary_arrest_year AS
            SELECT year, SUM(arrest) AS arrest_count
            FROM chicago_crime GROUP BY year ORDER BY year"""))
        conn.execute(text("DROP VIEW IF EXISTS vw_crime_yearly"))
        conn.execute(text("""CREATE VIEW vw_crime_yearly AS
            SELECT year, COUNT(*) AS total_crimes FROM chicago_crime GROUP BY year"""))
        conn.execute(text("DROP VIEW IF EXISTS vw_crime_by_category"))
        conn.execute(text("""CREATE VIEW vw_crime_by_category AS
            SELECT primary_type, COUNT(*) AS total_crimes
            FROM chicago_crime GROUP BY primary_type"""))
    log.success("✅ Summary tables and views created.")
    log.success("🎉 Pipeline completed successfully!")
    return True

# ==============================================================
# SECTION 0 : DATA PIPELINE  (UC1)
# ==============================================================
if section == "🗄 Data Pipeline":
    st.markdown('<div class="section-title">🗄 Data Pipeline (UC1)</div>', unsafe_allow_html=True)

    st.markdown("""
    This section runs the full **UC1 data pipeline** — loads raw CSV files,
    cleans and transforms the data, engineers features, and inserts everything
    into the SQLite database including UC4 summary tables and views.
    """)

    st.markdown("**Pipeline Steps:**")
    steps = {
        "Step 1": "Load raw CSV files",
        "Step 2": "Clean data (dedup, nulls, standardize text)",
        "Step 3": "Feature engineering (year, month, hour, day_of_week, time)",
        "Step 4": "NumPy missing value analysis",
        "Step 5": "Insert into SQLite (6 tables with FK constraints)",
        "Step 6": "Create UC4 summary tables & views"
    }
    for k, v in steps.items():
        st.markdown(f"- **{k}** — {v}")

    st.markdown("---")
    st.subheader("Run Pipeline")

    crime_file = st.text_input(
        "Crime CSV filename",
        value="chicago_crime_dataset.csv",
        help="Must be in the same folder as app_streamlit.py"
    )

    col1, col2 = st.columns([1, 3])
    with col1:
        run_btn = st.button("▶ Run Pipeline", type="primary", use_container_width=True)
    with col2:
        st.caption("⚠️ This will drop and recreate all tables. Existing data will be replaced.")

    if run_btn:
        log_area = st.empty()
        messages = []

        class Logger:
            def _render(self):
                log_area.code("\n".join(messages), language="bash")
            def info(self, msg):
                messages.append(f"  {msg}")
                self._render()
            def success(self, msg):
                messages.append(f"{msg}")
                self._render()
            def error(self, msg):
                messages.append(f"{msg}")
                self._render()
            def warning(self, msg):
                messages.append(f"  {msg}")
                self._render()

        log = Logger()
        with st.spinner("Running pipeline..."):
            success = run_pipeline(crime_file, log)

        if success:
            st.success("Pipeline completed! Refresh the page to see updated data in all sections.")
            st.cache_data.clear()
        else:
            st.error("Pipeline failed. Check the log above for details.")

    st.markdown("---")
    st.subheader("Current Database Status")
    try:
        tables = pd.read_sql(
            "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name",
            engine)
        views = pd.read_sql(
            "SELECT name FROM sqlite_master WHERE type='view' ORDER BY name",
            engine)

        col1, col2 = st.columns(2)
        with col1:
            st.markdown("**Tables**")
            for t in tables["name"]:
                try:
                    count = pd.read_sql(f"SELECT COUNT(*) AS n FROM {t}", engine).iloc[0]["n"]
                    st.markdown(f"- `{t}` — {count:,} rows")
                except Exception:
                    st.markdown(f"- `{t}`")
        with col2:
            st.markdown("**Views**")
            if views.empty:
                st.markdown("*No views found. Run the pipeline first.*")
            else:
                for v in views["name"]:
                    st.markdown(f"- `{v}`")
    except Exception:
        st.warning("Database not found or empty. Run the pipeline to initialise it.")

# ==============================================================
# SECTION 1 : CRIME OVERVIEW  (UC2 Task1 + UC4 Task5)
# ==============================================================
elif section == "📊 Crime Overview":
    st.markdown('<div class="section-title">📊 Crime Overview</div>', unsafe_allow_html=True)

    col1, col2 = st.columns(2)

    # UC2 Task 1 — Crime count per year bar
    with col1:
        st.subheader("Crime Count Per Year")
        crime_per_year = df.groupby("year").size()
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.bar(crime_per_year.index, crime_per_year.values, color="steelblue")
        for x, y in zip(crime_per_year.index, crime_per_year.values):
            ax.annotate(f"{y:,}", (x, y), textcoords="offset points",
                        xytext=(0, 5), ha="center", fontsize=8)
        ax.set_xlabel("Year")
        ax.set_ylabel("Number of Crimes")
        ax.set_title("Crime Count Per Year")
        ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{int(x):,}"))
        ax.set_xticks(crime_per_year.index)
        plt.xticks(rotation=0)
        plt.tight_layout()
        st.pyplot(fig)
        trend = "increasing 📈" if crime_per_year.iloc[-1] > crime_per_year.iloc[0] else "decreasing 📉"
        st.caption(f"Crime trend is **{trend}** from {int(crime_per_year.index[0])} to {int(crime_per_year.index[-1])}.")

    # Monthly crime trend line (new chart)
    with col2:
        st.subheader("Monthly Crime Trend")
        month_labels = ["Jan","Feb","Mar","Apr","May","Jun",
                        "Jul","Aug","Sep","Oct","Nov","Dec"]
        monthly_crime = df.groupby("month").size()
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.plot(monthly_crime.index, monthly_crime.values,
                marker="o", color="steelblue", linewidth=2.5, markersize=6)
        ax.fill_between(monthly_crime.index, monthly_crime.values,
                        alpha=0.15, color="steelblue")
        for x, y in zip(monthly_crime.index, monthly_crime.values):
            ax.annotate(f"{y:,}", (x, y), textcoords="offset points",
                        xytext=(0, 8), ha="center", fontsize=7.5)
        ax.set_xticks(range(1, 13))
        ax.set_xticklabels(month_labels)
        ax.set_xlabel("Month")
        ax.set_ylabel("Number of Crimes")
        ax.set_title("Monthly Crime Trend")
        ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{int(x):,}"))
        ax.grid(axis="y", linestyle="--", alpha=0.5)
        plt.tight_layout()
        st.pyplot(fig)
        peak_month = month_labels[int(monthly_crime.idxmax()) - 1]
        st.caption(f"Peak crime month: **{peak_month}**.")

    st.markdown("---")
    col3, col4 = st.columns(2)

    # UC2 Task 3 — Arrest pie
    with col3:
        st.subheader("Arrest Distribution")
        arrest_counts = df["arrest"].value_counts().sort_index()
        fig, ax = plt.subplots(figsize=(5, 4))
        ax.pie(
            arrest_counts.values,
            labels=["No Arrest", "Arrest"],
            autopct="%1.1f%%",
            startangle=90,
            colors=["#fc8181", "#68d391"]
        )
        ax.set_title("Arrest Distribution")
        plt.tight_layout()
        st.pyplot(fig)
        st.caption(f"Overall arrest rate: **{df['arrest'].mean()*100:.2f}%**")

    # UC4 Task 5 — Arrest count per year bar
    with col4:
        st.subheader("Arrest Count Per Year")
        try:
            arrest_year = pd.read_sql(
                "SELECT * FROM summary_arrest_year ORDER BY year", engine)
        except Exception:
            arrest_year = df.groupby("year")["arrest"].sum().reset_index()
            arrest_year.columns = ["year", "arrest_count"]
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.bar(arrest_year["year"], arrest_year["arrest_count"], color="coral")
        for x, y in zip(arrest_year["year"], arrest_year["arrest_count"]):
            ax.annotate(f"{int(y):,}", (x, y), textcoords="offset points",
                        xytext=(0, 5), ha="center", fontsize=8)
        ax.set_xlabel("Year")
        ax.set_ylabel("Total Arrests")
        ax.set_title("Arrest Count Per Year")
        ax.set_xticks(arrest_year["year"])
        plt.tight_layout()
        st.pyplot(fig)
        st.caption("Year-wise total arrests from `summary_arrest_year` table.")

# ==============================================================
# SECTION 2 : CRIME CATEGORIES  (UC2 Task2 + UC4 Task2)
# ==============================================================
elif section == "🚔 Crime Categories":
    st.markdown('<div class="section-title">🚔 Crime Category Analysis</div>', unsafe_allow_html=True)

    col1, col2 = st.columns(2)

    # UC2 Task 2 — Top 10 categories bar
    with col1:
        st.subheader("Top 10 Crime Categories")
        crime_category = df["primary_type"].value_counts().head(10)
        fig, ax = plt.subplots(figsize=(7, 5))
        sns.barplot(x=crime_category.values, y=crime_category.index,
                    palette="Blues_r", ax=ax)
        ax.set_xlabel("Crime Count")
        ax.set_ylabel("Crime Type")
        ax.set_title("Top 10 Crime Categories")
        plt.tight_layout()
        st.pyplot(fig)
        st.caption(f"Most frequent crime type: **{crime_category.idxmax()}**")

    # Arrest rate by crime type (new chart)
    with col2:
        st.subheader("Arrest Rate by Crime Type (Top 15)")
        arrest_by_type = (df.groupby("primary_type")["arrest"]
                          .mean().mul(100).round(2)
                          .sort_values(ascending=False).head(15))
        colors = ["#2ecc71" if v >= 50 else "steelblue" for v in arrest_by_type.values]
        fig, ax = plt.subplots(figsize=(7, 5))
        bars = ax.barh(arrest_by_type.index[::-1],
                       arrest_by_type.values[::-1],
                       color=colors[::-1])
        for bar, val in zip(bars, arrest_by_type.values[::-1]):
            ax.text(val + 0.5, bar.get_y() + bar.get_height() / 2,
                    f"{val:.1f}%", va="center", fontsize=8)
        ax.axvline(x=50, color="red", linestyle="--",
                   linewidth=1.2, alpha=0.6, label="50% threshold")
        ax.set_xlabel("Arrest Rate (%)")
        ax.set_title("Arrest Rate by Crime Type")
        ax.set_xlim(0, 115)
        ax.legend(fontsize=8)
        ax.grid(axis="x", linestyle="--", alpha=0.4)
        plt.tight_layout()
        st.pyplot(fig)
        st.caption("🟢 Green = above 50% arrest rate &nbsp;|&nbsp; 🔵 Blue = below 50%")

    # UC4 Task 2 — Top 5 with percentage table
    st.markdown("---")
    st.subheader("Top 5 Crime Categories with Percentage (UC4 SQL Query)")
    try:
        crime_pct = pd.read_sql("""
            SELECT *,
            ROUND(total_crimes * 100.0 / (SELECT SUM(total_crimes) FROM summary_crime_category), 2) AS percentage
            FROM summary_crime_category
            ORDER BY total_crimes DESC LIMIT 5
        """, engine)
    except Exception:
        crime_cat = df["primary_type"].value_counts().head(5).reset_index()
        crime_cat.columns = ["primary_type", "total_crimes"]
        crime_cat["percentage"] = (crime_cat["total_crimes"] / len(df) * 100).round(2)
        crime_pct = crime_cat
    st.dataframe(crime_pct, use_container_width=True)

# ==============================================================
# SECTION 3 : COMMUNITY ANALYSIS  (UC2 Task5 + UC3 Task2)
# ==============================================================
elif section == "🏙 Community Analysis":
    st.markdown('<div class="section-title">🏙 Community Analysis</div>', unsafe_allow_html=True)

    col1, col2 = st.columns(2)

    # UC2 Task 5 — Top 10 community areas bar
    with col1:
        st.subheader("Top 10 Community Areas by Crime")
        community = pd.read_sql("""
            SELECT cc.community_name, COUNT(c.id) AS total_crimes
            FROM chicago_crime c
            JOIN city_community cc ON c.community_code = cc.community_code
            GROUP BY cc.community_name
            ORDER BY total_crimes DESC
            LIMIT 10
        """, engine)
        fig, ax = plt.subplots(figsize=(7, 5))
        sns.barplot(data=community, x="total_crimes", y="community_name",
                    palette="Reds_r", ax=ax)
        ax.set_xlabel("Crime Count")
        ax.set_ylabel("Community Area")
        ax.set_title("Top 10 Community Areas by Crime Count")
        plt.tight_layout()
        st.pyplot(fig)
        st.caption(f"Highest crime area: **{community.iloc[0]['community_name']}** "
                   f"with {community.iloc[0]['total_crimes']:,} crimes.")

    # UC3 Task 2 — Box plot + mean line
    with col2:
        st.subheader("Crime Distribution Across Community Areas")
        community_all = pd.read_sql("""
            SELECT cc.community_name, COUNT(c.id) AS crime_count
            FROM chicago_crime c
            JOIN city_community cc ON c.community_code = cc.community_code
            GROUP BY cc.community_name
            ORDER BY crime_count DESC
        """, engine)
        mean_crime = np.mean(community_all["crime_count"])
        fig, ax = plt.subplots(figsize=(6, 5))
        ax.boxplot(community_all["crime_count"])
        ax.axhline(y=mean_crime, color="r", linestyle="--",
                   label=f"Mean: {mean_crime:.0f}")
        ax.set_ylabel("Crime Count")
        ax.set_title("Crime Distribution (Box Plot)")
        ax.legend()
        plt.tight_layout()
        st.pyplot(fig)

        # IQR outlier detection (UC3)
        Q1  = np.percentile(community_all["crime_count"], 25)
        Q3  = np.percentile(community_all["crime_count"], 75)
        IQR = Q3 - Q1
        lower = Q1 - 1.5 * IQR
        upper = Q3 + 1.5 * IQR
        outliers = community_all[
            (community_all["crime_count"] < lower) |
            (community_all["crime_count"] > upper)
        ]
        st.caption(f"Mean: **{mean_crime:.0f}** &nbsp;|&nbsp; "
                   f"IQR bounds: {lower:.0f} – {upper:.0f} &nbsp;|&nbsp; "
                   f"**{len(outliers)} outlier area(s)**")

    if not outliers.empty:
        st.subheader("Outlier Community Areas (UC3 IQR Detection)")
        st.dataframe(outliers.reset_index(drop=True), use_container_width=True)

# ==============================================================
# SECTION 4 : TIME PATTERNS  (UC3 Task1 + UC2 Task4)
# ==============================================================
elif section == "⏰ Time Patterns":
    st.markdown('<div class="section-title">⏰ Time Pattern Analysis</div>', unsafe_allow_html=True)

    col1, col2 = st.columns(2)

    # UC3 Task 1 — Crime by hour line
    with col1:
        st.subheader("Crime Intensity by Hour")
        crimes_by_hour = df.groupby("hour").size()
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.plot(crimes_by_hour.index, crimes_by_hour.values,
                marker="o", color="steelblue", linewidth=2)
        ax.fill_between(crimes_by_hour.index, crimes_by_hour.values,
                        alpha=0.15, color="steelblue")
        ax.set_xlabel("Hour of Day")
        ax.set_ylabel("Crime Count")
        ax.set_title("Crime Intensity by Hour of Day")
        ax.set_xticks(range(24))
        ax.grid(True, linestyle="--", alpha=0.5)
        plt.tight_layout()
        st.pyplot(fig)
        peak_hour = int(crimes_by_hour.idxmax())
        ampm = f"{peak_hour % 12 or 12} {'AM' if peak_hour < 12 else 'PM'}"
        st.caption(f"Peak crime hour: **{peak_hour}:00 ({ampm})**")

    # UC2 Task 4 — Heatmap month x day
    with col2:
        st.subheader("Crime Frequency Heatmap (Month × Day)")
        days_order  = ["Monday","Tuesday","Wednesday","Thursday",
                       "Friday","Saturday","Sunday"]
        pivot_table = pd.pivot_table(df, index="month", columns="day_of_week",
                                     values="id", aggfunc="count")
        pivot_table = pivot_table.reindex(columns=days_order)
        fig, ax = plt.subplots(figsize=(9, 5))
        sns.heatmap(pivot_table, cmap="YlOrRd", annot=True,
                    fmt=".0f", ax=ax, linewidths=0.3)
        ax.set_xlabel("Day of Week")
        ax.set_ylabel("Month")
        ax.set_title("Crime Frequency by Month and Day of Week")
        plt.tight_layout()
        st.pyplot(fig)
        st.caption("Darker cells indicate higher crime frequency.")

# ==============================================================
# SECTION 5 : STATISTICAL ANALYSIS  (UC3 Task3 + UC4 Tasks 2,4,5)
# ==============================================================
elif section == "📈 Statistical Analysis":
    st.markdown('<div class="section-title">📈 Statistical Analysis</div>', unsafe_allow_html=True)

    col1, col2 = st.columns(2)

    # UC3 Task 3 — Correlation matrix (exact columns from UC3)
    with col1:
        st.subheader("Correlation Matrix")
        numeric_df = df[["year","month","hour","arrest","domestic"]].dropna()
        # iucr_code is TEXT so excluded; matches spirit of UC3
        correlation = numeric_df.corr()
        fig, ax = plt.subplots(figsize=(7, 5))
        sns.heatmap(correlation, annot=True, cmap="coolwarm",
                    linewidths=0.5, fmt=".2f", ax=ax)
        ax.set_title("Correlation Matrix")
        plt.tight_layout()
        st.pyplot(fig)
        st.caption("Correlation between numeric crime features (UC3 Task 3).")

    # UC4 Task 5 — Crime count per year line from view
    with col2:
        st.subheader("Crime Count Per Year (SQL View)")
        try:
            yearly_df = pd.read_sql(
                "SELECT * FROM vw_crime_yearly ORDER BY year", engine)
        except Exception:
            yearly_df = df.groupby("year").size().reset_index()
            yearly_df.columns = ["year", "total_crimes"]
        fig, ax = plt.subplots(figsize=(7, 5))
        ax.plot(yearly_df["year"], yearly_df["total_crimes"],
                marker="o", linewidth=2, color="steelblue")
        ax.set_xlabel("Year")
        ax.set_ylabel("Total Crimes")
        ax.set_title("Crime Count Per Year (from vw_crime_yearly)")
        ax.grid(True, linestyle="--", alpha=0.5)
        ax.yaxis.set_major_formatter(
            mticker.FuncFormatter(lambda x, _: f"{int(x):,}"))
        ax.set_xticks(yearly_df["year"])
        plt.tight_layout()
        st.pyplot(fig)
        st.caption("Data sourced from `vw_crime_yearly` database view (UC4 Task 3 & 4).")

    # UC4 — Summary tables as tabs
    st.markdown("---")
    st.subheader("Summary Tables (UC4 Task 1 & 2)")
    tab1, tab2, tab3 = st.tabs([
        "📅 Crime Per Year",
        "🚔 Crime Category",
        "✅ Arrests Per Year"
    ])

    with tab1:
        try:
            data = pd.read_sql(
                "SELECT * FROM summary_crime_year ORDER BY year", engine)
        except Exception:
            data = df.groupby("year").size().reset_index()
            data.columns = ["year", "total_crimes"]
        st.dataframe(data, use_container_width=True)

    with tab2:
        try:
            data = pd.read_sql("""
                SELECT *,
                ROUND(total_crimes * 100.0 /
                    (SELECT SUM(total_crimes) FROM summary_crime_category), 2) AS percentage
                FROM summary_crime_category
                ORDER BY total_crimes DESC
            """, engine)
        except Exception:
            data = df["primary_type"].value_counts().reset_index()
            data.columns = ["primary_type", "total_crimes"]
            data["percentage"] = (data["total_crimes"] / len(df) * 100).round(2)
        st.dataframe(data, use_container_width=True)

    with tab3:
        try:
            data = pd.read_sql(
                "SELECT * FROM summary_arrest_year ORDER BY year", engine)
        except Exception:
            data = df.groupby("year")["arrest"].sum().reset_index()
            data.columns = ["year", "arrest_count"]
        st.dataframe(data, use_container_width=True)

    # UC4 Task 5 — Top 5 categories bar from view
    st.markdown("---")
    st.subheader("Top 5 Crime Categories (UC4 Task 5)")
    try:
        category_df = pd.read_sql(
            "SELECT * FROM vw_crime_by_category ORDER BY total_crimes DESC", engine)
    except Exception:
        category_df = df["primary_type"].value_counts().reset_index()
        category_df.columns = ["primary_type", "total_crimes"]
    top5 = category_df.head(5)
    fig, ax = plt.subplots(figsize=(10, 4))
    sns.barplot(data=top5, x="total_crimes", y="primary_type",
                palette="Reds_r", ax=ax)
    ax.set_xlabel("Crime Count")
    ax.set_ylabel("Crime Type")
    ax.set_title("Top 5 Crime Categories (from vw_crime_by_category)")
    plt.tight_layout()
    st.pyplot(fig)

# ==============================================================
# SECTION 6 : CRIME FILTER
# ==============================================================
elif section == "🔍 Crime Filter":
    st.markdown('<div class="section-title">🔍 Crime Filter</div>', unsafe_allow_html=True)

    col1, col2, col3 = st.columns(3)
    with col1:
        crime_types = ["All Types"] + sorted(df["primary_type"].dropna().unique().tolist())
        selected_type = st.selectbox("Crime Type", crime_types)
    with col2:
        years = ["All Years"] + sorted([int(y) for y in df["year"].dropna().unique()])
        selected_year = st.selectbox("Year", years)
    with col3:
        community_names = ["All Communities"] + sorted(
            communities["community_name"].dropna().unique().tolist())
        selected_community = st.selectbox("Community Area", community_names)

    # Build query
    query = """
        SELECT c.id, c.date, c.time, c.primary_type, c.description,
               c.arrest, c.domestic, c.year, cc.community_name
        FROM chicago_crime c
        JOIN city_community cc ON c.community_code = cc.community_code
        WHERE 1=1
    """
    params = {}
    if selected_type != "All Types":
        query += " AND c.primary_type = :crime_type"
        params["crime_type"] = selected_type
    if selected_year != "All Years":
        query += " AND c.year = :year"
        params["year"] = int(selected_year)
    if selected_community != "All Communities":
        query += " AND cc.community_name = :community"
        params["community"] = selected_community
    query += " LIMIT 200"

    filtered = pd.read_sql(text(query), engine, params=params)

    # Format columns
    filtered["arrest"]   = filtered["arrest"].astype(str).str.upper().map(
        {"1": "✅ Yes", "0": "❌ No", "TRUE": "✅ Yes", "FALSE": "❌ No"})
    filtered["domestic"] = filtered["domestic"].astype(str).str.upper().map(
        {"1": "Yes", "0": "No", "TRUE": "Yes", "FALSE": "No"})
    filtered = filtered.rename(columns={
        "id": "ID", "date": "Date", "time": "Time",
        "primary_type": "Crime Type", "description": "Description",
        "arrest": "Arrested", "domestic": "Domestic",
        "year": "Year", "community_name": "Community"
    })
    filtered = filtered[["ID","Date","Time","Crime Type","Description",
                          "Community","Year","Arrested","Domestic"]]

    # Active filter summary
    active = []
    if selected_type      != "All Types":       active.append(f"**Type:** {selected_type}")
    if selected_year      != "All Years":        active.append(f"**Year:** {selected_year}")
    if selected_community != "All Communities":  active.append(f"**Area:** {selected_community}")
    if active:
        st.info("🔎 Active filters: " + " &nbsp;|&nbsp; ".join(active))

    count = len(filtered)
    note  = " *(limited to 200 rows)*" if count == 200 else ""
    st.markdown(f"**{count}** result(s) found{note}")

    if not filtered.empty:
        st.dataframe(filtered, use_container_width=True, height=480)
    else:
        st.warning("No crimes found matching your selected filters.")

# ==============================================================
# FOOTER
# ==============================================================
st.markdown("""
<div class="footer">
    <strong>Chicago Crime Analytics Dashboard</strong><br><br>
    Python &nbsp;•&nbsp; Streamlit &nbsp;•&nbsp; SQLite &nbsp;•&nbsp;
    SQLAlchemy &nbsp;•&nbsp; Pandas &nbsp;•&nbsp; NumPy &nbsp;•&nbsp;
    Matplotlib &nbsp;•&nbsp; Seaborn &nbsp;•&nbsp; Bootstrap 5
</div>
""", unsafe_allow_html=True)