
import streamlit as st
import streamlit.components.v1 as components
import joblib
import yfinance as yf
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
from datetime import datetime
from html import escape
from pathlib import Path

# =====================================================
# 1. LOAD EXISTING TRAINED MODELS
# =====================================================

BASE_DIR = Path(__file__).resolve().parent

# Existing sentiment models
model = joblib.load(BASE_DIR / "models" / "sentiment_model.pkl")
vectorizer = joblib.load(BASE_DIR / "models" / "tfidf_vectorizer.pkl")

# Existing trained XGBoost market model
MARKET_MODEL_PATH = BASE_DIR / "models" / "market_model.pkl"
MARKET_ENCODER_PATH = BASE_DIR / "models" / "market_label_encoder.pkl"

market_model = None
market_encoder = None
market_model_error = None

try:
    market_model = joblib.load(MARKET_MODEL_PATH)
    market_encoder = joblib.load(MARKET_ENCODER_PATH)
except Exception as error:
    market_model_error = str(error)

# =====================================================
# 2. PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="FinSight | Market Intelligence",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =====================================================
# 3. SESSION STATE
# =====================================================

if "history" not in st.session_state:
    st.session_state.history = []

if "counts" not in st.session_state:
    st.session_state.counts = {
        "Positive": 0,
        "Negative": 0,
        "Neutral": 0
    }

# =====================================================
# 4. STOCK WATCHLIST AND STOCK SELECTION
# =====================================================

# Keep the existing dashboard watchlist unchanged
WATCHLIST = {
    "RELIANCE": "RELIANCE.NS",
    "TCS": "TCS.NS",
    "INFOSYS": "INFY.NS",
    "HDFC BANK": "HDFCBANK.NS",
    "ICICI BANK": "ICICIBANK.NS",
    "SBI": "SBIN.NS"
}

# Expanded selection: 30 Indian stocks
STOCK_OPTIONS = {
    "RELIANCE": "RELIANCE.NS",
    "TCS": "TCS.NS",
    "INFOSYS": "INFY.NS",
    "HDFC BANK": "HDFCBANK.NS",
    "ICICI BANK": "ICICIBANK.NS",
    "SBI": "SBIN.NS",
    "AXIS BANK": "AXISBANK.NS",
    "KOTAK MAHINDRA BANK": "KOTAKBANK.NS",
    "LARSEN & TOUBRO": "LT.NS",
    "ITC": "ITC.NS",
    "BHARTI AIRTEL": "BHARTIARTL.NS",
    "HINDUSTAN UNILEVER": "HINDUNILVR.NS",
    "MARUTI SUZUKI": "MARUTI.NS",
    "SUN PHARMA": "SUNPHARMA.NS",
    "HCL TECHNOLOGIES": "HCLTECH.NS",
    "WIPRO": "WIPRO.NS",
    "TATA STEEL": "TATASTEEL.NS",
    "NTPC": "NTPC.NS",
    "POWER GRID": "POWERGRID.NS",
    "ONGC": "ONGC.NS",
    "COAL INDIA": "COALINDIA.NS",
    "BAJAJ FINANCE": "BAJFINANCE.NS",
    "BAJAJ FINSERV": "BAJAJFINSV.NS",
    "ASIAN PAINTS": "ASIANPAINT.NS",
    "TITAN": "TITAN.NS",
    "ULTRATECH CEMENT": "ULTRACEMCO.NS",
    "NESTLE INDIA": "NESTLEIND.NS",
    "JSW STEEL": "JSWSTEEL.NS",
    "MAHINDRA & MAHINDRA": "M&M.NS",
    "ADANI PORTS": "ADANIPORTS.NS"
}

# =====================================================
# 5. CUSTOM CSS
# =====================================================

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background: #080E1B;
    color: #F1F5F9;
}

header[data-testid="stHeader"] {
    background: #080E1B;
}

.block-container {
    max-width: 1600px;
    padding: 1.5rem 2rem 2rem;
}

/* SIDEBAR */

[data-testid="stSidebar"] {
    background: #111D31 !important;
    border-right: 1px solid #30435F;
}

[data-testid="stSidebar"] > div {
    background: #111D31 !important;
}

[data-testid="stSidebar"] p,
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] span,
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] {
    color: #F1F5F9 !important;
}

[data-testid="stSidebar"] [data-testid="stRadio"] label {
    background: #192A42;
    border: 1px solid #293D59;
    border-radius: 9px;
    padding: 10px 12px;
    margin-bottom: 7px;
    font-weight: 600;
}

[data-testid="stSidebar"] [data-testid="stRadio"] label:hover {
    background: #254361;
}

[data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked) {
    background: #16495A;
    border: 1px solid #27C9C3;
}

/* HEADINGS */

h1, h2, h3 {
    color: #FFFFFF !important;
    font-weight: 800 !important;
}

.section-heading {
    color: #F8FAFC;
    font-size: 17px;
    font-weight: 800;
    margin: 20px 0 12px;
}

.muted {
    color: #9BAEC5;
    font-size: 12px;
}

/* HEADER */

.hero {
    background: linear-gradient(115deg,#162E4D,#14213A 60%,#10414B);
    border: 1px solid #2A526D;
    border-radius: 16px;
    padding: 22px 27px;
    margin-bottom: 18px;
}

.hero-label {
    color: #45DAD1;
    font-size: 10px;
    font-weight: 800;
    letter-spacing: 2px;
}

.hero-title {
    color: #FFFFFF;
    font-size: 29px;
    font-weight: 800;
    margin-top: 8px;
}

.hero-subtitle {
    color: #B4C7DA;
    font-size: 12px;
    margin-top: 5px;
}

/* METRIC CARDS */

.metric-card {
    background: linear-gradient(145deg,#182940,#111D30);
    border: 1px solid #30445F;
    border-radius: 13px;
    padding: 17px;
    min-height: 122px;
}

.metric-top {
    display: flex;
    justify-content: space-between;
    align-items: center;
}

.metric-label {
    color: #B3C3D7;
    font-size: 10px;
    font-weight: 700;
    letter-spacing: 0.7px;
}

.metric-icon {
    font-size: 18px;
}

.metric-value {
    color: #FFFFFF;
    font-size: 24px;
    font-weight: 800;
    margin-top: 13px;
}

.metric-change {
    font-size: 11px;
    font-weight: 700;
    margin-top: 5px;
}

/* PANELS */

.panel {
    background: #111D30;
    border: 1px solid #2A3D56;
    border-radius: 13px;
    padding: 16px;
    margin-bottom: 12px;
}

.panel-heading {
    color: #FFFFFF;
    font-size: 14px;
    font-weight: 800;
}

.panel-caption {
    color: #8FA5BE;
    font-size: 10px;
    margin-top: 4px;
}

/* WATCHLIST */

.stock-row {
    display: flex;
    justify-content: space-between;
    align-items: center;
    background: #16253A;
    border: 1px solid #293D56;
    border-radius: 9px;
    padding: 11px 13px;
    margin-bottom: 8px;
}

.stock-name {
    color: #F1F5F9;
    font-size: 12px;
    font-weight: 700;
}

.stock-price {
    color: #FFFFFF;
    font-size: 12px;
    font-weight: 700;
}

.stock-change {
    font-size: 11px;
    font-weight: 700;
}

/* NEWS */

.news-card {
    background: #16253A;
    border: 1px solid #293D56;
    border-radius: 10px;
    padding: 13px;
    margin-bottom: 9px;
}

.news-title {
    color: #F1F5F9;
    font-size: 12px;
    font-weight: 600;
    line-height: 1.6;
}

.news-source {
    color: #8FA5BE;
    font-size: 10px;
    margin-top: 7px;
}

/* ANALYZER */

.stTextArea textarea {
    background: #111D30 !important;
    color: white !important;
    border: 1px solid #3A506C !important;
    border-radius: 10px !important;
    font-size: 14px !important;
}

.stTextArea textarea::placeholder {
    color: #8FA5BE !important;
}

.stButton > button {
    background: linear-gradient(90deg,#12BEB7,#2689D9);
    color: #FFFFFF !important;
    border: none;
    border-radius: 9px;
    font-weight: 800;
    min-height: 43px;
}

.stButton > button:hover {
    background: linear-gradient(90deg,#0C9E9A,#176DB8);
    color: white !important;
    border: none;
}

/* SELECT BOX */

div[data-baseweb="select"] > div {
    background: #172940;
    border-color: #405675;
}

div[data-baseweb="select"] * {
    color: #FFFFFF !important;
}

/* PLOTLY */

[data-testid="stPlotlyChart"] {
    background: #111D30;
    border: 1px solid #2A3D56;
    border-radius: 12px;
    padding: 4px;
}

/* FOOTER */

.footer {
    text-align: center;
    color: #8195AC;
    font-size: 10px;
    padding: 20px;
}

</style>
""", unsafe_allow_html=True)

# =====================================================
# 6. MARKET DATA FUNCTIONS
# =====================================================

@st.cache_data(ttl=300)
def get_stock_data(symbol, period="1mo"):

    try:
        ticker = yf.Ticker(symbol)

        data = ticker.history(
            period=period,
            interval="1d",
            auto_adjust=True
        )

        if data.empty:
            return pd.DataFrame()

        return data.dropna(subset=["Close"])

    except Exception:
        return pd.DataFrame()


@st.cache_data(ttl=300)
def get_stock_news(symbol):

    try:
        news_items = yf.Ticker(symbol).news
        results = []

        for item in news_items[:8]:

            content = item.get("content", item)

            title = (
                content.get("title")
                or item.get("title")
                or "Financial market update"
            )

            provider = content.get("provider", {})

            if isinstance(provider, dict):
                publisher = provider.get(
                    "displayName", "News source"
                )
            else:
                publisher = "News source"

            canonical = content.get("canonicalUrl", {})

            link = (
                canonical.get("url", "")
                if isinstance(canonical, dict)
                else ""
            )

            results.append({
                "title": title,
                "publisher": publisher,
                "link": link
            })

        return results

    except Exception:
        return []


# =====================================================
# 7. COMMON HTML COMPONENTS
# =====================================================

def show_hero(title, subtitle, section):

    st.markdown(f"""
    <div class="hero">
        <div class="hero-label">{section}</div>
        <div class="hero-title">{title}</div>
        <div class="hero-subtitle">{subtitle}</div>
    </div>
    """, unsafe_allow_html=True)


def show_metric(label, value, icon, change="", color="#40D5CD"):

    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-top">
            <div class="metric-label">{label}</div>
            <div class="metric-icon">{icon}</div>
        </div>
        <div class="metric-value">{value}</div>
        <div class="metric-change" style="color:{color};">
            {change}
        </div>
    </div>
    """, unsafe_allow_html=True)


def show_panel_heading(title, caption=""):

    st.markdown(f"""
    <div style="margin-bottom:12px;">
        <div class="panel-heading">{title}</div>
        <div class="panel-caption">{caption}</div>
    </div>
    """, unsafe_allow_html=True)


def make_chart_layout(fig, height=320):

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#111D30",
        plot_bgcolor="#111D30",
        font=dict(
            family="Inter",
            color="#C5D2E2",
            size=11
        ),
        height=height,
        margin=dict(l=12, r=12, t=15, b=12),
        hovermode="x unified"
    )

    fig.update_xaxes(
        showgrid=False,
        zeroline=False
    )

    fig.update_yaxes(
        gridcolor="#273950",
        zeroline=False
    )

    return fig




# =====================================================
# 8. SIDEBAR NAVIGATION
# =====================================================

with st.sidebar:

    # BRAND
    st.markdown("""
    <div style="padding:12px 4px 25px;">
        <div style="font-size:29px;font-weight:800;color:#FFFFFF;">
            FIN<span style="color:#39D6CE;">SIGHT</span>
        </div>
        <div style="font-size:10px;letter-spacing:2px;color:#B3C5D9;">
            FINANCIAL INTELLIGENCE
        </div>
    </div>
    """, unsafe_allow_html=True)

    # NAVIGATION
    st.markdown("### NAVIGATION")

    page = st.radio(
        "Choose page",
        ["Dashboard", "Sentiment Analyzer", "Market Prediction"],
        label_visibility="collapsed",
        key="main_navigation"
    )

    st.divider()

    # MARKET WATCH
    st.markdown("### MARKET WATCH")

    selected_company = st.selectbox(
        "Select stock",
        list(STOCK_OPTIONS.keys()),
        index=0,
        key="selected_stock"
    )

    selected_symbol = STOCK_OPTIONS[selected_company]

    st.markdown("---")

    # ABOUT FINSIGHT
    st.markdown("""
    <div style="
        background:linear-gradient(145deg,#192D44,#111D31);
        border:1px solid #36506B;
        padding:16px;
        border-radius:13px;
        margin-top:8px;
    ">

        <div style="
            color:#42D9CF;
            font-size:11px;
            font-weight:800;
            letter-spacing:1.5px;
            margin-bottom:13px;
        ">
            ABOUT FINSIGHT
        </div>

        <div style="
            color:#FFFFFF;
            font-size:15px;
            font-weight:700;
            margin-bottom:8px;
        ">
            Financial Intelligence
        </div>

        <div style="
            color:#B4C6D9;
            font-size:11px;
            line-height:1.7;
        ">
            A machine learning platform for analyzing
            financial news sentiment and exploring
            stock market movements.
        </div>

        <hr style="border-color:#36506B;margin:15px 0;">

        <div style="
            color:#42D9CF;
            font-size:10px;
            font-weight:800;
            letter-spacing:1px;
            margin-bottom:12px;
        ">
            PLATFORM FEATURES
        </div>

        <div style="color:#FFFFFF;font-size:12px;margin-bottom:11px;">
            ◈ Financial News Analysis
        </div>

        <div style="color:#FFFFFF;font-size:12px;margin-bottom:11px;">
            ◈ Sentiment Classification
        </div>

        <div style="color:#FFFFFF;font-size:12px;margin-bottom:11px;">
            ◈ Market Movement Prediction
        </div>

        <div style="color:#FFFFFF;font-size:12px;">
            ◈ Interactive Market Dashboard
        </div>

        <hr style="border-color:#36506B;margin:15px 0;">

        <div style="
            color:#8195AC;
            font-size:9px;
            text-align:center;
            letter-spacing:1px;
        ">
            FINSIGHT ANALYTICS
        </div>

    </div>
    """, unsafe_allow_html=True)

    # FOOTER
    st.markdown("""
    <div style="
        margin-top:20px;
        color:#8195AC;
        font-size:9px;
        text-align:center;
        line-height:1.7;
    ">
        FINANCIAL NEWS & MARKET INTELLIGENCE
        <br>
        Educational Machine Learning Project
    </div>
    """, unsafe_allow_html=True)

# =====================================================
# 9. DASHBOARD
# =====================================================

if page == "Dashboard":

    show_hero(
        "Market Intelligence",
        "Your financial market overview at a glance.",
        "FINANCIAL ANALYTICS  /  DASHBOARD"
    )

    # ---------------------------------------------
    # GET SELECTED STOCK DATA
    # ---------------------------------------------

    with st.spinner("Loading stock market data..."):

        data = get_stock_data(selected_symbol, "1mo")

    st.markdown(
        '<div class="section-heading">MARKET OVERVIEW</div>',
        unsafe_allow_html=True
    )

    if not data.empty:

        latest_price = float(data["Close"].iloc[-1])

        previous_price = (
            float(data["Close"].iloc[-2])
            if len(data) > 1
            else latest_price
        )

        daily_change = latest_price - previous_price

        daily_percentage = (
            daily_change / previous_price * 100
            if previous_price != 0
            else 0
        )

        volume = int(data["Volume"].iloc[-1])

        arrow = "▲" if daily_change >= 0 else "▼"

        change_color = (
            "#37D6A0" if daily_change >= 0 else "#FF7185"
        )

        # FOUR TOP CARDS

        m1, m2, m3, m4 = st.columns(4)

        with m1:
            show_metric(
                "SELECTED STOCK",
                selected_company,
                "🏢",
                selected_symbol
            )

        with m2:
            show_metric(
                "LATEST CLOSE",
                f"₹{latest_price:,.2f}",
                "💰",
                "Latest available daily close"
            )

        with m3:
            show_metric(
                "DAILY CHANGE",
                f"{arrow} {abs(daily_percentage):.2f}%",
                "📈",
                f"₹{daily_change:+,.2f}",
                change_color
            )

        with m4:
            show_metric(
                "TRADING VOLUME",
                f"{volume:,}",
                "📊",
                "Latest available session"
            )

        # -----------------------------------------
        # MAIN CHART + DONUT CHART
        # -----------------------------------------

        st.markdown(
            '<div class="section-heading">MARKET ANALYTICS</div>',
            unsafe_allow_html=True
        )

        left, right = st.columns([1.85, 1])

        with left:

            with st.container(border=True):

                show_panel_heading(
                    "Stock Price Movement",
                    f"{selected_company} · Historical closing prices"
                )

                period = st.selectbox(
                    "Time period",
                    ["1mo", "3mo", "6mo", "1y"],
                    format_func=lambda x: {
                        "1mo": "1 Month",
                        "3mo": "3 Months",
                        "6mo": "6 Months",
                        "1y": "1 Year"
                    }[x],
                    key="chart_period"
                )

                chart_data = (
                    data if period == "1mo"
                    else get_stock_data(selected_symbol, period)
                )

                if not chart_data.empty:

                    fig = go.Figure()

                    fig.add_trace(go.Scatter(
                        x=chart_data.index,
                        y=chart_data["Close"],
                        mode="lines",
                        name="Closing Price",
                        line=dict(
                            color="#35D5CE",
                            width=2.8
                        ),
                        fill="tozeroy",
                        fillcolor="rgba(53,213,206,0.10)"
                    ))

                    fig.update_layout(
                        yaxis_title="Price (INR)",
                        showlegend=False
                    )

                    make_chart_layout(fig, 330)

                    st.plotly_chart(
                        fig,
                        use_container_width=True,
                        config={"displayModeBar": False}
                    )

        with right:

            with st.container(border=True):

                show_panel_heading(
                    "Sentiment Distribution",
                    "Your session prediction statistics"
                )

                total = len(st.session_state.history)

                positive = st.session_state.counts["Positive"]
                negative = st.session_state.counts["Negative"]
                neutral = st.session_state.counts["Neutral"]

                if total:

                    donut = go.Figure(data=[
                        go.Pie(
                            labels=[
                                "Positive",
                                "Negative",
                                "Neutral"
                            ],
                            values=[
                                positive,
                                negative,
                                neutral
                            ],
                            hole=0.72,
                            marker=dict(
                                colors=[
                                    "#37D6A0",
                                    "#FF7185",
                                    "#F4C76A"
                                ],
                                line=dict(
                                    color="#111D30",
                                    width=4
                                )
                            ),
                            textinfo="none"
                        )
                    ])

                    donut.update_layout(
                        annotations=[dict(
                            text=f"<b>{total}</b><br><span style='font-size:10px'>ANALYSES</span>",
                            x=0.5,
                            y=0.5,
                            showarrow=False,
                            font=dict(
                                color="white",
                                size=21
                            )
                        )],
                        showlegend=False
                    )

                    make_chart_layout(donut, 245)

                    st.plotly_chart(
                        donut,
                        use_container_width=True,
                        config={"displayModeBar": False}
                    )

                    for name, count, color in [
                        ("Positive", positive, "#37D6A0"),
                        ("Negative", negative, "#FF7185"),
                        ("Neutral", neutral, "#F4C76A")
                    ]:

                        pct = count / total * 100

                        st.markdown(f"""
                        <div style="display:flex;justify-content:space-between;
                                    margin:9px 2px;font-size:11px;">
                            <span style="color:{color};font-weight:700;">
                                ● {name}
                            </span>
                            <span style="color:white;font-weight:700;">
                                {pct:.1f}%
                            </span>
                        </div>
                        """, unsafe_allow_html=True)

                else:

                    st.markdown("""
                    <div style="padding:65px 10px;text-align:center;
                                color:#A5B8CE;">
                        <div style="font-size:35px;">◉</div>
                        <div style="font-size:13px;font-weight:700;">
                            No analysis yet
                        </div>
                        <div style="font-size:11px;margin-top:6px;">
                            Start analyzing financial news.
                        </div>
                    </div>
                    """, unsafe_allow_html=True)

        # -----------------------------------------
        # WATCHLIST AND VOLUME
        # -----------------------------------------

        st.markdown(
            '<div class="section-heading">MARKET WATCHLIST</div>',
            unsafe_allow_html=True
        )

        watch_col, volume_col = st.columns([1, 1.4])

        with watch_col:

            with st.container(border=True):

                show_panel_heading(
                    "Stocks to Watch",
                    "Latest available daily prices"
                )

                for company, symbol in WATCHLIST.items():

                    stock = get_stock_data(symbol, "5d")

                    if stock.empty:
                        continue

                    price = float(stock["Close"].iloc[-1])

                    previous = (
                        float(stock["Close"].iloc[-2])
                        if len(stock) > 1
                        else price
                    )

                    change_pct = (
                        (price - previous) / previous * 100
                        if previous
                        else 0
                    )

                    color = (
                        "#37D6A0"
                        if change_pct >= 0
                        else "#FF7185"
                    )

                    arrow = "▲" if change_pct >= 0 else "▼"

                    st.markdown(f"""
                    <div class="stock-row">
                        <div class="stock-name">{company}</div>
                        <div style="text-align:right;">
                            <div class="stock-price">
                                ₹{price:,.2f}
                            </div>
                            <div class="stock-change"
                                 style="color:{color};">
                                {arrow} {abs(change_pct):.2f}%
                            </div>
                        </div>
                    </div>
                    """, unsafe_allow_html=True)

        with volume_col:

            with st.container(border=True):

                show_panel_heading(
                    "Trading Volume",
                    f"{selected_company} · Daily trading activity"
                )

                volume_fig = go.Figure()

                volume_fig.add_trace(go.Bar(
                    x=chart_data.index,
                    y=chart_data["Volume"],
                    marker_color="#438FCB",
                    name="Volume"
                ))

                volume_fig.update_layout(
                    showlegend=False,
                    yaxis_title="Shares traded"
                )

                make_chart_layout(volume_fig, 300)

                st.plotly_chart(
                    volume_fig,
                    use_container_width=True,
                    config={"displayModeBar": False}
                )

        # -----------------------------------------
        # MARKET PERFORMANCE COMPARISON
        # -----------------------------------------

        st.markdown(
            '<div class="section-heading">STOCK PERFORMANCE</div>',
            unsafe_allow_html=True
        )

        with st.container(border=True):

            show_panel_heading(
                "Monthly Price Performance",
                "Percentage change across selected watchlist stocks"
            )

            performance = []

            for company, symbol in WATCHLIST.items():

                stock = get_stock_data(symbol, "1mo")

                if len(stock) >= 2:

                    first = float(stock["Close"].iloc[0])
                    last = float(stock["Close"].iloc[-1])

                    if first:
                        pct = (last - first) / first * 100

                        performance.append({
                            "Company": company,
                            "Change": pct
                        })

            if performance:

                perf_df = pd.DataFrame(performance)

                perf_df = perf_df.sort_values("Change")

                perf_fig = px.bar(
                    perf_df,
                    x="Change",
                    y="Company",
                    orientation="h",
                    color="Change",
                    color_continuous_scale=[
                        "#FF7185",
                        "#657B9B",
                        "#37D6A0"
                    ],
                    text=perf_df["Change"].map(
                        lambda x: f"{x:+.2f}%"
                    )
                )

                perf_fig.update_traces(
                    textposition="outside",
                    cliponaxis=False
                )

                perf_fig.update_layout(
                    showlegend=False,
                    xaxis_title="Price change (%)",
                    yaxis_title="",
                    coloraxis_showscale=False
                )

                make_chart_layout(perf_fig, 300)

                st.plotly_chart(
                    perf_fig,
                    use_container_width=True,
                    config={"displayModeBar": False}
                )

        # -----------------------------------------
        # RECENT FINANCIAL NEWS
        # -----------------------------------------

        st.markdown(
            '<div class="section-heading">LATEST MARKET NEWS</div>',
            unsafe_allow_html=True
        )

        with st.container(border=True):

            show_panel_heading(
                "Financial News Feed",
                f"Latest available headlines for {selected_company}"
            )

            news_items = get_stock_news(selected_symbol)

            if news_items:

                for item in news_items:

                    st.markdown(f"""
                    <div class="news-card">
                        <div class="news-title">
                            {escape(item["title"])}
                        </div>
                        <div class="news-source">
                            {escape(item["publisher"])}
                        </div>
                    </div>
                    """, unsafe_allow_html=True)

                    if item["link"]:
                        st.markdown(
                            f"[Read original news]({item['link']})"
                        )

            else:

                st.info("Market news is currently unavailable.")

    else:

        st.warning(
            "Unable to retrieve stock data. "
            "Check your internet connection or try another stock."
        )

    st.markdown("""
    <div class="footer">
        FINSIGHT · FINANCIAL MARKET INTELLIGENCE
        <br>
        Stock data and news are provided by Yahoo Finance.
        Market data may be delayed or unavailable.
        <br>
        Sentiment analytics are based on predictions made in this session.
    </div>
    """, unsafe_allow_html=True)


# =====================================================
# 10. SENTIMENT ANALYZER
# =====================================================

elif page == "Sentiment Analyzer":

    show_hero(
        "AI Sentiment Analyzer",
        "Analyze financial headlines with machine learning.",
        "ARTIFICIAL INTELLIGENCE / SENTIMENT ANALYSIS"
    )

    left, right = st.columns([1.4, 0.8])

    with left:

        with st.container(border=True):

            show_panel_heading(
                "Financial News Input",
                "Enter the financial news you want to analyze."
            )

            news = st.text_area(
                "News",
                placeholder=(
                    "Example: The company reported strong "
                    "quarterly revenue and increased profits..."
                ),
                height=190,
                label_visibility="collapsed"
            )

            analyze = st.button(
                "✦  ANALYZE SENTIMENT",
                use_container_width=True
            )

            if analyze:

                if not news.strip():

                    st.warning("Please enter financial news.")

                else:

                    try:

                        transformed = vectorizer.transform([news])

                        prediction = model.predict(transformed)[0]

                        sentiment = str(prediction).strip().title()

                        if sentiment not in [
                            "Positive",
                            "Negative",
                            "Neutral"
                        ]:

                            st.error(
                                f"Unexpected model output: {prediction}"
                            )

                        else:

                            confidence = None

                            if hasattr(model, "predict_proba"):

                                probabilities = model.predict_proba(
                                    transformed
                                )[0]

                                confidence = (
                                    float(max(probabilities)) * 100
                                )

                            st.session_state.counts[
                                sentiment
                            ] += 1

                            st.session_state.history.append({
                                "news": news.strip(),
                                "sentiment": sentiment,
                                "time": datetime.now().strftime(
                                    "%d %b %Y, %I:%M %p"
                                ),
                                "confidence": confidence
                            })

                            st.session_state.history = (
                                st.session_state.history[-50:]
                            )

                            colors = {
                                "Positive": "#37D6A0",
                                "Negative": "#FF7185",
                                "Neutral": "#F4C76A"
                            }

                            symbols = {
                                "Positive": "↗",
                                "Negative": "↘",
                                "Neutral": "●"
                            }

                            color = colors[sentiment]

                            st.markdown(f"""
                            <div class="panel"
                                 style="margin-top:18px;
                                        border-color:{color};">
                                <div class="metric-label">
                                    PREDICTION RESULT
                                </div>
                                <div style="font-size:30px;
                                            font-weight:800;
                                            color:{color};
                                            margin:15px 0;">
                                    {symbols[sentiment]} {sentiment}
                                </div>
                                <div style="color:#A5B8CE;font-size:11px;">
                                    MODEL CONFIDENCE
                                </div>
                                <div style="color:white;font-size:25px;
                                            font-weight:800;margin-top:5px;">
                                    {f"{confidence:.2f}%" if confidence is not None else "Unavailable"}
                                </div>
                            </div>
                            """, unsafe_allow_html=True)

                            st.success("Analysis completed.")

                    except Exception as e:

                        st.error(f"Prediction error: {e}")

    with right:

        with st.container(border=True):

            show_panel_heading(
                "Session Summary",
                "Your prediction statistics"
            )

            total = len(st.session_state.history)

            st.metric(
                "Total Analyses",
                total
            )

            for name, color in [
                ("Positive", "#37D6A0"),
                ("Negative", "#FF7185"),
                ("Neutral", "#F4C76A")
            ]:

                count = st.session_state.counts[name]

                pct = (
                    count / total * 100
                    if total else 0
                )

                st.markdown(f"""
                <div style="margin:18px 0;">
                    <div style="display:flex;justify-content:space-between;
                                font-size:12px;margin-bottom:7px;">
                        <span style="color:{color};font-weight:700;">
                            {name}
                        </span>
                        <span style="color:white;font-weight:700;">
                            {pct:.1f}%
                        </span>
                    </div>
                    <div style="height:8px;background:#293B53;
                                border-radius:20px;overflow:hidden;">
                        <div style="height:8px;width:{pct}%;
                                    background:{color};
                                    border-radius:20px;"></div>
                    </div>
                </div>
                """, unsafe_allow_html=True)

    # -----------------------------------------
    # RECENT ANALYSIS HISTORY
    # -----------------------------------------

    st.markdown(
        '<div class="section-heading">RECENT PREDICTIONS</div>',
        unsafe_allow_html=True
    )

    if st.session_state.history:

        for item in reversed(st.session_state.history[-8:]):

            sentiment = item["sentiment"]

            color = {
                "Positive": "#37D6A0",
                "Negative": "#FF7185",
                "Neutral": "#F4C76A"
            }[sentiment]

            st.markdown(f"""
            <div class="news-card">
                <div class="news-title">
                    {escape(item["news"][:220])}
                </div>
                <div style="display:flex;justify-content:space-between;
                            margin-top:10px;">
                    <span style="color:{color};font-size:11px;
                                 font-weight:800;">
                        {escape(sentiment)}
                    </span>
                    <span style="color:#8FA5BE;font-size:10px;">
                        {escape(item["time"])}
                    </span>
                </div>
            </div>
            """, unsafe_allow_html=True)

    else:

        st.info("Your prediction history will appear here.")

    st.markdown("""
    <div class="footer">
        FINSIGHT · AI SENTIMENT INTELLIGENCE
        <br>
        Model probabilities are not guarantees of prediction accuracy.
    </div>
    """, unsafe_allow_html=True)


# =====================================================
# 11. MARKET PREDICTION
# =====================================================

elif page == "Market Prediction":

    show_hero(
        "Market Movement Prediction",
        "Explore an XGBoost model prediction using the latest available stock data.",
        "ARTIFICIAL INTELLIGENCE / MARKET PREDICTION"
    )

    if market_model is None or market_encoder is None:
        st.error(
            "The XGBoost model could not be loaded. Check that these files exist: "
            "models/market_model.pkl and models/market_label_encoder.pkl"
        )
        if market_model_error:
            st.caption(f"Model loading detail: {market_model_error}")

    else:
        st.markdown(
            '<div class="section-heading">PREDICTION SETTINGS</div>',
            unsafe_allow_html=True
        )

        prediction_company = st.selectbox(
            "Choose a stock for prediction",
            list(WATCHLIST.keys()),
            key="prediction_company"
        )
        prediction_symbol = WATCHLIST[prediction_company]

        with st.spinner("Retrieving the latest available market data..."):
            prediction_data = get_stock_data(prediction_symbol, "3mo")

        if prediction_data.empty:
            st.warning(
                "Market data is currently unavailable for this stock. "
                "Please try again later or choose another stock."
            )

        else:
            required_features = ["Open", "High", "Low", "Close", "Volume"]

            missing_features = [
                feature for feature in required_features
                if feature not in prediction_data.columns
            ]

            if missing_features:
                st.error(
                    "The market data is missing required model features: "
                    + ", ".join(missing_features)
                )

            else:
                valid_data = prediction_data.dropna(
                    subset=required_features
                )

                if valid_data.empty:
                    st.warning("No complete OHLCV record is available for prediction.")

                else:
                    latest = valid_data.iloc[-1]

                    # Keep the feature order identical to model training:
                    # Open, High, Low, Close, Volume.
                    latest_features = [[
                        float(latest["Open"]),
                        float(latest["High"]),
                        float(latest["Low"]),
                        float(latest["Close"]),
                        float(latest["Volume"])
                    ]]

                    try:
                        encoded_prediction = int(
                            market_model.predict(latest_features)[0]
                        )
                        predicted_movement = str(
                            market_encoder.inverse_transform(
                                [encoded_prediction]
                            )[0]
                        )

                        confidence = None
                        class_probabilities = None

                        if hasattr(market_model, "predict_proba"):
                            probabilities = market_model.predict_proba(
                                latest_features
                            )[0]
                            confidence = float(max(probabilities)) * 100

                            class_names = market_encoder.inverse_transform(
                                list(range(len(probabilities)))
                            )
                            class_probabilities = {
                                str(class_names[index]): float(probabilities[index]) * 100
                                for index in range(len(probabilities))
                            }

                        movement_styles = {
                            "Up": ("↗", "#37D6A0", "Positive movement class"),
                            "Down": ("↘", "#FF7185", "Negative movement class"),
                            "Neutral": ("→", "#F4C76A", "Neutral movement class")
                        }

                        symbol, movement_color, movement_description = (
                            movement_styles.get(
                                predicted_movement,
                                ("•", "#65B8E8", "Model output")
                            )
                        )

                        st.markdown(
                            '<div class="section-heading">LATEST MARKET SNAPSHOT</div>',
                            unsafe_allow_html=True
                        )

                        p1, p2, p3, p4 = st.columns(4)

                        with p1:
                            show_metric(
                                "SELECTED STOCK",
                                prediction_company,
                                "🏢",
                                prediction_symbol
                            )

                        with p2:
                            show_metric(
                                "LATEST CLOSE",
                                f"₹{float(latest['Close']):,.2f}",
                                "💰",
                                "Latest available daily close"
                            )

                        with p3:
                            show_metric(
                                "TRADING VOLUME",
                                f"{int(latest['Volume']):,}",
                                "📊",
                                "Latest available session"
                            )

                        with p4:
                            show_metric(
                                "MODEL CONFIDENCE",
                                f"{confidence:.1f}%" if confidence is not None else "N/A",
                                "🎯",
                                "Model probability, not a guarantee"
                            )

                        st.markdown(
                            '<div class="section-heading">XGBOOST PREDICTION</div>',
                            unsafe_allow_html=True
                        )

                        result_left, result_right = st.columns([1.15, 1])

                        with result_left:
                            st.markdown(f"""
                            <div class="panel" style="border:1px solid {movement_color};
                                                       min-height:190px;">
                                <div class="metric-label">PREDICTED MARKET MOVEMENT</div>
                                <div style="font-size:42px;font-weight:800;
                                            color:{movement_color};margin:18px 0 8px;">
                                    {symbol} {escape(predicted_movement)}
                                </div>
                                <div style="color:#B4C6D9;font-size:12px;">
                                    {escape(movement_description)}
                                </div>
                                <div style="color:#8195AC;font-size:10px;margin-top:16px;">
                                    Based on the latest available OHLCV record.
                                </div>
                            </div>
                            """, unsafe_allow_html=True)

                        with result_right:
                            with st.container(border=True):
                                show_panel_heading(
                                    "Class Probability",
                                    "Probability scores returned by XGBoost"
                                )

                                if class_probabilities:
                                    for class_name in ["Up", "Down", "Neutral"]:
                                        if class_name not in class_probabilities:
                                            continue

                                        class_color = movement_styles[class_name][1]
                                        class_pct = class_probabilities[class_name]

                                        st.markdown(f"""
                                        <div style="margin:15px 0;">
                                            <div style="display:flex;justify-content:space-between;
                                                        color:#F1F5F9;font-size:12px;
                                                        margin-bottom:6px;">
                                                <span style="color:{class_color};
                                                             font-weight:700;">
                                                    {class_name}
                                                </span>
                                                <span>{class_pct:.2f}%</span>
                                            </div>
                                            <div style="height:9px;background:#293B53;
                                                        border-radius:20px;overflow:hidden;">
                                                <div style="height:9px;width:{class_pct:.2f}%;
                                                            background:{class_color};
                                                            border-radius:20px;"></div>
                                            </div>
                                        </div>
                                        """, unsafe_allow_html=True)
                                else:
                                    st.info(
                                        "Probability scores are unavailable for this model."
                                    )

                        st.markdown(
                            '<div class="section-heading">RECENT PRICE HISTORY</div>',
                            unsafe_allow_html=True
                        )

                        chart_left, chart_right = st.columns([1.6, 1])

                        with chart_left:
                            with st.container(border=True):
                                show_panel_heading(
                                    "Closing Price Trend",
                                    f"{prediction_company} · Last 3 months"
                                )

                                price_fig = go.Figure()
                                price_fig.add_trace(go.Scatter(
                                    x=valid_data.index,
                                    y=valid_data["Close"],
                                    mode="lines",
                                    name="Closing price",
                                    line=dict(color="#35D5CE", width=2.5),
                                    fill="tozeroy",
                                    fillcolor="rgba(53,213,206,0.09)"
                                ))
                                price_fig.update_layout(
                                    showlegend=False,
                                    yaxis_title="Price (INR)"
                                )
                                make_chart_layout(price_fig, 310)
                                st.plotly_chart(
                                    price_fig,
                                    use_container_width=True,
                                    config={"displayModeBar": False}
                                )

                        with chart_right:
                            with st.container(border=True):
                                show_panel_heading(
                                    "Latest OHLCV Inputs",
                                    "Values supplied to the XGBoost model"
                                )

                                input_labels = [
                                    ("Open", "Open"),
                                    ("High", "High"),
                                    ("Low", "Low"),
                                    ("Close", "Close"),
                                    ("Volume", "Volume")
                                ]

                                for label, column in input_labels:
                                    value = (
                                        f"{int(latest[column]):,}"
                                        if column == "Volume"
                                        else f"₹{float(latest[column]):,.2f}"
                                    )
                                    st.markdown(f"""
                                    <div style="display:flex;justify-content:space-between;
                                                padding:11px 4px;
                                                border-bottom:1px solid #293B53;
                                                font-size:12px;">
                                        <span style="color:#AFC0D3;">{label}</span>
                                        <strong style="color:#FFFFFF;">{value}</strong>
                                    </div>
                                    """, unsafe_allow_html=True)

                        st.markdown("""
                        <div class="panel" style="margin-top:12px;">
                            <div class="panel-heading">How to interpret this result</div>
                            <div style="color:#B4C6D9;font-size:11px;line-height:1.8;
                                        margin-top:8px;">
                                This page demonstrates the trained XGBoost classifier.
                                The output is a model classification based on five market
                                features. It is not a guaranteed forecast or a recommendation
                                to buy or sell a stock. Confidence is the model's predicted
                                class probability and does not establish real-world accuracy.
                                Results depend on the training dataset and its similarity
                                to the selected stock's data.
                            </div>
                        </div>
                        """, unsafe_allow_html=True)

                    except Exception as error:
                        st.error(f"Market prediction could not be completed: {error}")

    st.markdown("""
    <div class="footer">
        FINSIGHT · XGBOOST MARKET INTELLIGENCE
        <br>
        Predictions are experimental model outputs, not financial advice.
    </div>
    """, unsafe_allow_html=True)
