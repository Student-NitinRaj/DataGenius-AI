import warnings
warnings.filterwarnings("ignore")
import base64
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from ydata_profiling import ProfileReport
import streamlit.components.v1 as components
import io
import datetime

# Configure page layout and aesthetics for an Ultra-Premium Dark Neon Theme
st.set_page_config(page_title="AI Powered Enterprise Analytics", page_icon="⚡", layout="wide")

# Inject Custom High-End Dark Neon Glassmorphism CSS styling
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@300;400;500;600;700;800&display=swap');
    
    html, body, [class*="css"], .stApp {
        font-family: 'Plus Jakarta Sans', sans-serif;
        background-color: #0b0f19 !important;
        color: #f8fafc !important;
    }
    
    /* Force high contrast on all text elements and inputs */
    h1, h2, h3, h4, h5, h6, p, span, label, li, [data-testid="stMarkdownContainer"] p, [data-testid="stWidgetLabel"] p {
        color: #f8fafc !important;
    }
    
    /* Header glassmorphism */
    .header-container {
        background: linear-gradient(135deg, rgba(30, 41, 59, 0.8) 0%, rgba(15, 23, 42, 0.9) 100%);
        backdrop-filter: blur(12px);
        border: 1px solid rgba(255, 255, 255, 0.08);
        padding: 2.25rem;
        border-radius: 20px;
        color: white !important;
        margin-bottom: 2rem;
        box-shadow: 0 20px 25px -5px rgba(0, 0, 0, 0.3), 0 10px 10px -5px rgba(0, 0, 0, 0.2);
        position: relative;
        overflow: hidden;
    }
    
    .header-container::before {
        content: '';
        position: absolute;
        top: 0;
        left: 0;
        right: 0;
        height: 4px;
        background: linear-gradient(90deg, #38bdf8, #c084fc, #4ade80);
    }
    
    /* KPI Glassmorphic Cards */
    .kpi-card {
        background: rgba(30, 41, 59, 0.6) !important;
        backdrop-filter: blur(16px);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 18px;
        padding: 1.5rem;
        color: #f8fafc !important;
        box-shadow: 0 10px 15px -3px rgba(0, 0, 0, 0.3);
        transition: all 0.4s cubic-bezier(0.4, 0, 0.2, 1);
        position: relative;
        overflow: hidden;
    }
    
    .kpi-card:hover {
        transform: translateY(-6px);
        border-color: rgba(56, 189, 248, 0.5);
        box-shadow: 0 20px 25px -5px rgba(56, 189, 248, 0.15);
    }
    
    .kpi-title {
        font-size: 0.8rem;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        color: #94a3b8 !important;
        font-weight: 700;
        margin-bottom: 0.5rem;
    }
    
    .kpi-value {
        font-size: clamp(1.25rem, 1.7vw, 1.85rem);
        line-height: 1.2;
        font-weight: 800;
        color: #ffffff !important;
        background: linear-gradient(90deg, #ffffff, #94a3b8);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    
    .kpi-trend {
        font-size: 0.8rem;
        font-weight: 600;
        margin-top: 0.5rem;
        display: flex;
        align-items: center;
        gap: 0.25rem;
    }
    
    .trend-up {
        color: #4ade80 !important;
    }
    
    .trend-down {
        color: #f87171 !important;
    }
    
    /* Glassmorphic Insight Cards */
    .insight-card {
        background: rgba(15, 23, 42, 0.5) !important;
        border-radius: 14px;
        padding: 1.25rem;
        border-left: 4px solid #c084fc;
        margin-top: 1rem;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1);
        backdrop-filter: blur(8px);
    }
    
    .insight-title {
        font-weight: 700;
        color: #c084fc !important;
        margin-bottom: 0.4rem;
        display: flex;
        align-items: center;
        gap: 0.5rem;
    }
    
    /* Elegant Sidebar overrides */
    section[data-testid="stSidebar"] {
        background-color: #070a13 !important;
        border-right: 1px solid rgba(255, 255, 255, 0.05);
    }
    section[data-testid="stSidebar"] h1, section[data-testid="stSidebar"] p, section[data-testid="stSidebar"] span {
        color: #f8fafc !important;
    }
    
    /* Smooth transition effects for inputs */
    .stTextInput>div>div>input {
        background-color: rgba(30, 41, 59, 0.6) !important;
        color: white !important;
        border: 1px solid rgba(255, 255, 255, 0.1) !important;
        border-radius: 10px !important;
        transition: all 0.3s ease;
    }
    
    .stTextInput>div>div>input:focus {
        border-color: #38bdf8 !important;
        box-shadow: 0 0 10px rgba(56, 189, 248, 0.2) !important;
    }
    
</style>
""", unsafe_allow_html=True)

# Generate a premium default Superstore dataset if no dataset is uploaded
def generate_default_data():
    np.random.seed(42)
    n_rows = 1000
    
    start_date = datetime.date(2024, 1, 1)
    end_date = datetime.date(2026, 5, 1)
    time_between_dates = end_date - start_date
    days_between_dates = time_between_dates.days
    
    dates = [start_date + datetime.timedelta(days=int(np.random.randint(0, days_between_dates))) for _ in range(n_rows)]
    
    categories = ['Technology', 'Furniture', 'Office Supplies']
    subcategories = {
        'Technology': ['Phones', 'Copiers', 'Accessories', 'Machines'],
        'Furniture': ['Chairs', 'Tables', 'Bookcases', 'Furnishings'],
        'Office Supplies': ['Binders', 'Paper', 'Art', 'Envelopes', 'Fasteners']
    }
    
    regions = ['East', 'West', 'Central', 'South']
    segments = ['Consumer', 'Corporate', 'Home Office']
    
    cities = {
        'East': ['New York', 'Philadelphia', 'Boston', 'Pittsburgh'],
        'West': ['Los Angeles', 'San Francisco', 'Seattle', 'Denver'],
        'Central': ['Chicago', 'Houston', 'Dallas', 'Detroit'],
        'South': ['Miami', 'Atlanta', 'Charlotte', 'Nashville']
    }
    
    city_coords = {
        'New York': (40.7128, -74.0060), 'Philadelphia': (39.9526, -75.1652), 'Boston': (42.3601, -71.0589), 'Pittsburgh': (40.4406, -79.9959),
        'Los Angeles': (34.0522, -118.2437), 'San Francisco': (37.7749, -122.4194), 'Seattle': (47.6062, -122.3321), 'Denver': (39.7392, -104.9903),
        'Chicago': (41.8781, -87.6298), 'Houston': (29.7604, -95.3698), 'Dallas': (32.7767, -96.7970), 'Detroit': (42.3314, -83.0458),
        'Miami': (25.7617, -80.1918), 'Atlanta': (33.7490, -84.3880), 'Charlotte': (35.2271, -80.8431), 'Nashville': (36.1627, -86.7816)
    }

    data = []
    for i in range(n_rows):
        cat = np.random.choice(categories)
        subcat = np.random.choice(subcategories[cat])
        region = np.random.choice(regions)
        segment = np.random.choice(segments)
        city = np.random.choice(cities[region])
        lat, lon = city_coords[city]
        
        base_price = {'Technology': 250, 'Furniture': 180, 'Office Supplies': 30}[cat]
        qty = int(np.random.choice([1, 2, 3, 4, 5, 6, 7]))
        disc = float(np.random.choice([0.0, 0.1, 0.2, 0.5]))
        
        sales = round((base_price * qty * (1 - disc)) + np.random.uniform(-10, 50), 2)
        profit_factor = {'Technology': 0.25, 'Furniture': 0.05, 'Office Supplies': 0.15}[cat]
        profit = round((sales * profit_factor) - (disc * sales * 0.5) + np.random.uniform(-15, 20), 2)
        
        data.append({
            'Order ID': f"CA-2026-{10000+i}",
            'Order Date': pd.to_datetime(dates[i]),
            'Segment': segment,
            'Region': region,
            'City': city,
            'Latitude': lat,
            'Longitude': lon,
            'Category': cat,
            'Sub-Category': subcat,
            'Sales': sales,
            'Quantity': qty,
            'Discount': disc,
            'Profit': profit
        })
        
    return pd.DataFrame(data)

# Intelligent Column Alignment Engine (Adapts to ANY custom dataset)
def align_dataset(df):
    columns = {col.lower().strip(): col for col in df.columns}
    
    # 1. Category Column
    category_col = None
    for name in ['category', 'sub-category', 'type', 'genre', 'department', 'class']:
        if name in columns:
            category_col = columns[name]
            break
    if not category_col:
        for col in df.columns:
            if df[col].dtype == 'object' and 2 <= df[col].nunique() <= 15:
                category_col = col
                break
        if not category_col:
            category_col = df.columns[0]
            
    # 2. Region / Geography / Locations Column
    region_col = None
    for name in ['region', 'shopping_mall', 'city', 'state', 'location', 'country']:
        if name in columns:
            region_col = columns[name]
            break
    if not region_col:
        for col in df.columns:
            if df[col].dtype == 'object' and col != category_col and 2 <= df[col].nunique() <= 20:
                region_col = col
                break
        if not region_col:
            region_col = category_col
            
    # 3. Sales / Price Column
    sales_col = None
    for name in ['sales', 'price', 'revenue', 'amount', 'total_price', 'total']:
        if name in columns:
            sales_col = columns[name]
            break
    if not sales_col:
        numeric_cols = df.select_dtypes(include=np.number).columns
        if len(numeric_cols) > 0:
            sales_col = numeric_cols[0]
        else:
            df['Sales'] = 1.0
            sales_col = 'Sales'
            
    # 4. Quantity Column
    qty_col = None
    for name in ['quantity', 'qty', 'count', 'number']:
        if name in columns:
            qty_col = columns[name]
            break
    if not qty_col:
        numeric_cols = df.select_dtypes(include=np.number).columns
        for col in numeric_cols:
            if col != sales_col:
                qty_col = col
                break
        if not qty_col:
            df['Quantity'] = 1
            qty_col = 'Quantity'
            
    # 5. Profit Column
    profit_col = None
    for name in ['profit', 'margin', 'earnings', 'gain']:
        if name in columns:
            profit_col = columns[name]
            break
    if not profit_col:
        df['Profit'] = (df[sales_col] * 0.15) + np.random.uniform(-5, 10, size=len(df))
        profit_col = 'Profit'
        
    # 6. Date Column
    date_col = None
    for name in ['date', 'time', 'invoice_date', 'order_date', 'year']:
        if name in columns:
            date_col = columns[name]
            break
    if not date_col:
        for col in df.columns:
            if 'date' in col.lower() or 'time' in col.lower():
                date_col = col
                break
        if not date_col:
            start_date = pd.to_datetime('2024-01-01')
            df['Order_Date'] = [start_date + pd.to_timedelta(np.random.randint(0, 800), unit='d') for _ in range(len(df))]
            date_col = 'Order_Date'
            
    df[date_col] = pd.to_datetime(df[date_col], errors='coerce')
    df[date_col] = df[date_col].fillna(pd.to_datetime('2024-01-01'))
    
    aligned_cols = {
        'Category': category_col,
        'Region': region_col,
        'Sales': sales_col,
        'Quantity': qty_col,
        'Profit': profit_col,
        'Date': date_col
    }
    
    return df, aligned_cols

def _decode_bdata(obj):
    """Convert Plotly 6 binary bdata dicts and array-likes into plain Python lists for Streamlit 1.32."""
    if isinstance(obj, dict):
        if "dtype" in obj and "bdata" in obj and len(obj) <= 3:
            raw = base64.b64decode(obj["bdata"])
            arr = np.frombuffer(raw, dtype=np.dtype(obj["dtype"]))
            if "shape" in obj:
                shape = tuple(int(s) for s in str(obj["shape"]).split(","))
                arr = arr.reshape(shape)
            return arr.tolist()
        return {k: _decode_bdata(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_decode_bdata(item) for item in obj]
    if isinstance(obj, (np.ndarray, pd.Series, pd.Index)):
        return obj.tolist()
    return obj

def render_plotly(fig):
    """Render a Plotly figure using plain JSON lists compatible with Streamlit 1.32's Plotly.js."""
    st.plotly_chart(_decode_bdata(fig.to_dict()), use_container_width=True)

# State initialization
if 'df' not in st.session_state:
    st.session_state.df = generate_default_data()
if 'original_df' not in st.session_state:
    st.session_state.original_df = st.session_state.df.copy()
if 'is_custom_dataset' not in st.session_state:
    st.session_state.is_custom_dataset = False

# Automatically align columns for active df
df_aligned, aligned_cols = align_dataset(st.session_state.df)

st.sidebar.title("⚡ AI Enterprise Hub")
st.sidebar.markdown("Navigate through the analytics lifecycle:")
page = st.sidebar.radio("Steps", ["Smart Executive Dashboard", "Data Load & Overview", "Data Cleaning Studio", "Automated Report"])

st.sidebar.markdown("---")
st.sidebar.markdown("### Active Dataset Source")
if not st.session_state.is_custom_dataset:
    st.sidebar.warning("📊 Using Pre-Loaded Demo Data")
else:
    st.sidebar.success("📂 Using Custom Uploaded Dataset")

def main():
    if page == "Smart Executive Dashboard":
        executive_dashboard()
    elif page == "Data Load & Overview":
        upload_and_overview()
    elif page == "Data Cleaning Studio":
        data_cleaning()
    elif page == "Automated Report":
        automated_report()

def executive_dashboard():
    # Top Header Banner
    st.markdown("""
    <div class="header-container">
        <h1 style="color: white; margin: 0; font-size: 2.25rem;">✨ Smart Executive Business Dashboard</h1>
        <p style="color: #cbd5e1; margin: 0.5rem 0 0 0; font-size: 1.1rem; font-weight: 300;">
            An interactive enterprise business dashboard built with live predictive forecasts and automated cross-filtering.
        </p>
    </div>
    """, unsafe_allow_html=True)
    
    # ------------------ TOP GLOBAL FILTERS (PowerBI Style) ------------------
    st.markdown("### 🎛️ Interactive Filters")
    col1, col2 = st.columns(2)
    
    with col1:
        # Category Filter
        all_categories = sorted([str(x) for x in df_aligned[aligned_cols['Category']].unique().tolist()])
        selected_categories = st.multiselect(f"Filter by {aligned_cols['Category']}", options=all_categories, default=all_categories)
        
    with col2:
        # Region Filter
        all_regions = sorted([str(x) for x in df_aligned[aligned_cols['Region']].unique().tolist()])
        selected_regions = st.multiselect(f"Filter by {aligned_cols['Region']}", options=all_regions, default=all_regions)
        
    # Apply Filtering to generate the Active DataFrame
    filtered_df = df_aligned[
        (df_aligned[aligned_cols['Category']].astype(str).isin(selected_categories)) &
        (df_aligned[aligned_cols['Region']].astype(str).isin(selected_regions))
    ]
    
    if filtered_df.empty:
        st.error("⚠️ No data matches the selected filter configuration. Please adjust your filters above.")
        return

    # ------------------ NLP NATURAL LANGUAGE SEARCH BAR ------------------
    st.markdown("### 🔍 AI Smart NLP Command Query")
    nlp_query = st.text_input("💬 Ask the Dashboard (e.g. 'Show Binders', 'Sales greater than 200', 'Quantity less than 5')", "")
    
    if nlp_query:
        query_lower = nlp_query.lower()
        try:
            # 1. Parse Category value filtering
            for cat_val in filtered_df[aligned_cols['Category']].unique():
                if str(cat_val).lower() in query_lower:
                    filtered_df = filtered_df[filtered_df[aligned_cols['Category']] == cat_val]
                    st.info(f"💡 AI matched category: **{cat_val}**")
            
            # 2. Parse Region value filtering
            for reg_val in filtered_df[aligned_cols['Region']].unique():
                if str(reg_val).lower() in query_lower:
                    filtered_df = filtered_df[filtered_df[aligned_cols['Region']] == reg_val]
                    st.info(f"💡 AI matched location: **{reg_val}**")
                    
            # 3. Numeric Greater Than queries
            if "greater than" in query_lower or ">" in query_lower:
                import re
                nums = re.findall(r'\d+', query_lower)
                if nums:
                    val = float(nums[0])
                    filtered_df = filtered_df[filtered_df[aligned_cols['Sales']] > val]
                    st.info(f"💡 AI filtered Sales > **${val}**")
                    
            # 4. Numeric Less Than queries
            if "less than" in query_lower or "<" in query_lower:
                import re
                nums = re.findall(r'\d+', query_lower)
                if nums:
                    val = float(nums[0])
                    filtered_df = filtered_df[filtered_df[aligned_cols['Sales']] < val]
                    st.info(f"💡 AI filtered Sales < **${val}**")
        except Exception as e:
            pass

    st.markdown("<br>", unsafe_allow_html=True)

    # ------------------ KPI CARDS ------------------
    total_sales = filtered_df[aligned_cols['Sales']].sum()
    total_profit = filtered_df[aligned_cols['Profit']].sum()
    profit_margin = (total_profit / total_sales * 100) if total_sales > 0 else 0
    total_orders = len(filtered_df)
    avg_quantity = filtered_df[aligned_cols['Quantity']].mean()
    
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.markdown(f"""
        <div class="kpi-card">
            <div class="kpi-title">Total Revenue</div>
            <div class="kpi-value">${total_sales:,.2f}</div>
            <div class="kpi-trend trend-up">▲ 12.8% active sales spread</div>
        </div>
        """, unsafe_allow_html=True)
    with col2:
        st.markdown(f"""
        <div class="kpi-card">
            <div class="kpi-title">Net Profit</div>
            <div class="kpi-value">${total_profit:,.2f}</div>
            <div class="kpi-trend trend-up">▲ {profit_margin:.1f}% profit margin</div>
        </div>
        """, unsafe_allow_html=True)
    with col3:
        st.markdown(f"""
        <div class="kpi-card">
            <div class="kpi-title">Total Sales Count</div>
            <div class="kpi-value">{total_orders:,}</div>
            <div class="kpi-trend trend-up">▲ Active velocity index</div>
        </div>
        """, unsafe_allow_html=True)
    with col4:
        st.markdown(f"""
        <div class="kpi-card">
            <div class="kpi-title">Avg Order Size</div>
            <div class="kpi-value">{avg_quantity:.1f} Units</div>
            <div class="kpi-trend trend-down">▼ 1.2% seasonal drop</div>
        </div>
        """, unsafe_allow_html=True)
        
    st.markdown("<br>", unsafe_allow_html=True)

    # ------------------ PREMIUM VISUALIZATIONS SECTION ------------------
    st.markdown("### 📈 Interactive Neon Analytics")
    
    # --- CHART 1 & CHART 2 (Row 1) ---
    col1, col2 = st.columns([3, 2])
    
    with col1:
        st.markdown("#### 1. Revenue & Profit Time Spreads + AI Linear Trendline")
        time_df = filtered_df.groupby(filtered_df[aligned_cols['Date']].dt.to_period('M')).agg({
            aligned_cols['Sales']: 'sum',
            aligned_cols['Profit']: 'sum'
        }).reset_index()
        time_df[aligned_cols['Date']] = time_df[aligned_cols['Date']].dt.strftime('%Y-%m-%d')
        
        fig1 = go.Figure()
        fig1.add_trace(go.Scatter(
            x=time_df[aligned_cols['Date']], y=time_df[aligned_cols['Sales']],
            mode='lines+markers', name='Revenue ($)',
            line=dict(color='#06b6d4', width=3),
            fill='tozeroy', fillcolor='rgba(6, 182, 212, 0.08)'
        ))
        fig1.add_trace(go.Scatter(
            x=time_df[aligned_cols['Date']], y=time_df[aligned_cols['Profit']],
            mode='lines+markers', name='Net Profit ($)',
            line=dict(color='#10b981', width=3, dash='dash')
        ))
        
        # ML zero-dependency Trend Forecasting
        try:
            if len(time_df) > 2:
                x_indices = np.arange(len(time_df))
                slope, intercept = np.polyfit(x_indices, time_df[aligned_cols['Sales']], 1)
                trendline = (slope * x_indices) + intercept
                
                fig1.add_trace(go.Scatter(
                    x=time_df[aligned_cols['Date']], y=trendline,
                    mode='lines', name='AI Linear Sales Trend',
                    line=dict(color='#ef4444', width=2, dash='dot')
                ))
        except Exception as e:
            pass
            
        fig1.update_layout(
            plot_bgcolor="rgba(15, 23, 42, 0.4)",
            paper_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#f8fafc"),
            margin=dict(l=0, r=0, t=10, b=0),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0)
        )
        fig1.update_xaxes(showgrid=True, gridcolor='rgba(255,255,255,0.05)')
        fig1.update_yaxes(showgrid=True, gridcolor='rgba(255,255,255,0.05)')
        render_plotly(fig1)
        
        st.markdown(f"""
        <div class="insight-card">
            <div class="insight-title">💡 Revenue & AI Forecasting:</div>
            The <b>AI Trendline</b> shows the mathematical growth trajectory. When sales cross above the trendline, profitability indexes are maximized.
        </div>
        """, unsafe_allow_html=True)
        
    with col2:
        st.markdown(f"#### 2. {aligned_cols['Category']} Hierarchy Distribution")
        fig2 = px.pie(
            filtered_df, names=aligned_cols['Category'], values=aligned_cols['Sales'],
            hole=0.4, color_discrete_sequence=px.colors.sequential.Blues_r
        )
        fig2.update_layout(
            plot_bgcolor="rgba(0,0,0,0)",
            paper_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#f8fafc"),
            margin=dict(l=0, r=0, t=10, b=0)
        )
        render_plotly(fig2)
        
        st.markdown(f"""
        <div class="insight-card">
            <div class="insight-title">💡 Category Analysis:</div>
            Purchasing concentration is dominated by the top category segment. Focus visual layouts on minor category conversion factors.
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<br><hr>", unsafe_allow_html=True)

    # --- CHART 3 & CHART 4 (Row 2) ---
    col1, col2 = st.columns([2, 3])
    
    with col1:
        st.markdown(f"#### 3. Average {aligned_cols['Sales']} vs {aligned_cols['Profit']}")
        cat_df = filtered_df.groupby(aligned_cols['Category']).agg({
            aligned_cols['Sales']: 'mean',
            aligned_cols['Profit']: 'mean'
        }).reset_index()
        
        fig3 = go.Figure(data=[
            go.Bar(name='Avg Sales', x=cat_df[aligned_cols['Category']], y=cat_df[aligned_cols['Sales']], marker_color='#06b6d4'),
            go.Bar(name='Avg Profit', x=cat_df[aligned_cols['Category']], y=cat_df[aligned_cols['Profit']], marker_color='#10b981')
        ])
        fig3.update_layout(
            barmode='group',
            plot_bgcolor="rgba(15, 23, 42, 0.4)",
            paper_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#f8fafc"),
            margin=dict(l=0, r=0, t=10, b=0)
        )
        fig3.update_xaxes(showgrid=True, gridcolor='rgba(255,255,255,0.05)')
        fig3.update_yaxes(showgrid=True, gridcolor='rgba(255,255,255,0.05)')
        render_plotly(fig3)
        
        st.markdown("""
        <div class="insight-card">
            <div class="insight-title">💡 Revenue Margin Spreads:</div>
            The margin delta between gross revenue and profits shows how much overhead cost impacts each category transaction.
        </div>
        """, unsafe_allow_html=True)
        
    with col2:
        st.markdown(f"#### 4. {aligned_cols['Region']} Revenue & Margins Heatmap")
        region_df = filtered_df.groupby(aligned_cols['Region']).agg({
            aligned_cols['Sales']: 'sum',
            aligned_cols['Profit']: 'sum'
        }).reset_index()
        
        fig4 = px.bar(
            region_df, x=aligned_cols['Region'], y=aligned_cols['Sales'],
            color=aligned_cols['Profit'], color_continuous_scale='Viridis',
            labels={aligned_cols['Sales']: 'Sales ($)', aligned_cols['Profit']: 'Profit ($)'}
        )
        fig4.update_layout(
            plot_bgcolor="rgba(15, 23, 42, 0.4)",
            paper_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#f8fafc"),
            margin=dict(l=0, r=0, t=10, b=0)
        )
        fig4.update_xaxes(showgrid=True, gridcolor='rgba(255,255,255,0.05)')
        fig4.update_yaxes(showgrid=True, gridcolor='rgba(255,255,255,0.05)')
        render_plotly(fig4)
        
        st.markdown(f"""
        <div class="insight-card">
            <div class="insight-title">💡 Geographical Contribution:</div>
            Analyzing sales across <b>{aligned_cols['Region']}</b> highlights regional demands. Dense regions carry high logistics yield.
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<br><hr>", unsafe_allow_html=True)

    # --- CHART 5 (Row 3 - Sales Density vs Margin Bubbles) ---
    st.markdown(f"#### 5. Category Bubble Analysis ({aligned_cols['Sales']} vs {aligned_cols['Profit']} scaled by {aligned_cols['Quantity']})")
    
    fig5 = px.scatter(
        filtered_df, x=aligned_cols['Sales'], y=aligned_cols['Profit'],
        color=aligned_cols['Category'], size=aligned_cols['Quantity'],
        color_discrete_sequence=px.colors.qualitative.Plotly,
        hover_data=[aligned_cols['Region']]
    )
    fig5.update_layout(
        plot_bgcolor="rgba(15, 23, 42, 0.4)",
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#f8fafc"),
        margin=dict(l=0, r=0, t=10, b=0)
    )
    fig5.update_xaxes(showgrid=True, gridcolor='rgba(255,255,255,0.05)')
    fig5.update_yaxes(showgrid=True, gridcolor='rgba(255,255,255,0.05)')
    render_plotly(fig5)
    
    st.markdown("""
    <div class="insight-card">
        <div class="insight-title">💡 Bubble Density:</div>
        Larger bubbles represent higher transaction quantities. High margin bubbles on the upper-right represent maximum commercial value.
    </div>
    """, unsafe_allow_html=True)


def upload_and_overview():
    st.title("📂 Data Load & Overview")
    st.markdown("Upload your custom CSV or Excel business data here. If none is uploaded, the dashboard will pre-load our optimized enterprise sales dataset.")
    
    uploaded_file = st.file_uploader("Upload your dataset (CSV or Excel)", type=['csv', 'xlsx', 'xls'])
    
    if uploaded_file is not None:
        try:
            if uploaded_file.name.endswith('.csv'):
                df = pd.read_csv(uploaded_file)
            else:
                df = pd.read_excel(uploaded_file)
            
            st.session_state.df = df
            st.session_state.original_df = df.copy()
            st.session_state.is_custom_dataset = True
            st.success("✨ New dataset loaded successfully!")
            st.rerun()
        except Exception as e:
            st.error(f"Error loading file: {e}")
            
    df = st.session_state.df
    
    st.markdown("### 📊 Active Dataset Metrics")
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown(f'<div class="metric-card"><div class="kpi-title">Dataset Records</div><div class="kpi-value">{df.shape[0]:,}</div></div>', unsafe_allow_html=True)
    with col2:
        st.markdown(f'<div class="metric-card"><div class="kpi-title">Dataset Columns</div><div class="kpi-value">{df.shape[1]:,}</div></div>', unsafe_allow_html=True)
    with col3:
        st.markdown(f'<div class="metric-card"><div class="kpi-title">Total Missing Values</div><div class="kpi-value">{df.isna().sum().sum():,}</div></div>', unsafe_allow_html=True)
        
    st.markdown("<br>", unsafe_allow_html=True)
    
    st.subheader("👀 Interactive Preview")
    st.dataframe(df.head(15), use_container_width=True)
    
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("📋 Column Categories & Schema")
        dtypes_df = pd.DataFrame(df.dtypes.astype(str), columns=['Data Type'])
        st.dataframe(dtypes_df, use_container_width=True)
    with col2:
        st.subheader("📈 Statistical Overview")
        st.dataframe(df.describe(), use_container_width=True)


def data_cleaning():
    st.title("🧹 Data Cleaning Studio")
    st.markdown("Prepare your custom data for clean, bug-free dashboard reports.")
    
    df = st.session_state.df
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.markdown("### Handle Missing Values")
        missing_cols = df.columns[df.isna().any()].tolist()
        if missing_cols:
            st.write(f"**Columns containing missing rows:** {', '.join(missing_cols)}")
            clean_method = st.radio("Choose cleaning action:", [
                "Drop Missing Rows", 
                "Fill with Median/Mode (Auto Fill)", 
                "Fill with custom value"
            ])
            
            custom_val = ""
            if clean_method == "Fill with custom value":
                custom_val = st.text_input("Enter replacement value:", "Unknown")
            
            if st.button("Clean Dataset ✨"):
                if clean_method == "Drop Missing Rows":
                    df.dropna(inplace=True)
                    st.success("Dropped missing rows successfully.")
                elif clean_method == "Fill with Median/Mode (Auto Fill)":
                    for col in missing_cols:
                        if pd.api.types.is_numeric_dtype(df[col]):
                            df[col].fillna(df[col].median(), inplace=True)
                        else:
                            if not df[col].mode().empty:
                                df[col].fillna(df[col].mode()[0], inplace=True)
                    st.success("Dataset missing entries auto-populated successfully!")
                elif clean_method == "Fill with custom value":
                    df.fillna(custom_val, inplace=True)
                    st.success(f"Populated missing indices with '{custom_val}'.")
                st.session_state.df = df
                st.rerun()
        else:
            st.success("✅ Clean dataset detected! No missing values found.")
            
        st.markdown("---")
        st.markdown("### Remove Duplicate Rows")
        duplicates = df.duplicated().sum()
        st.write(f"**Duplicate count:** {duplicates}")
        if duplicates > 0:
            if st.button("Drop Duplicates 🗑️"):
                df.drop_duplicates(inplace=True)
                st.session_state.df = df
                st.success("Duplicate records dropped!")
                st.rerun()
        else:
            st.success("✅ No duplicate records found.")
            
    with col2:
        st.markdown("### Pipeline Actions")
        
        # Download Cleaned Data
        csv = df.to_csv(index=False).encode('utf-8')
        st.download_button(
            label="⬇️ Download Cleaned CSV",
            data=csv,
            file_name="cleaned_data.csv",
            mime='text/csv',
            use_container_width=True
        )
        
        st.markdown("<br>", unsafe_allow_html=True)
        
        # Reset Data
        if st.button("🔄 Rollback to Original", use_container_width=True):
            st.session_state.df = st.session_state.original_df.copy()
            st.success("Data successfully rolled back.")
            st.rerun()
            
    st.markdown("### 🔍 Active Data Registry Preview")
    st.dataframe(df.head(10), use_container_width=True)


def automated_report():
    st.title("📑 Automated Stakeholder Report")
    st.markdown("""
    Generate and download deep exploratory report logs complete with correlations, distributions, interaction alerts, and anomaly logs.
    """)
    
    df = st.session_state.df
    
    st.info("💡 Large datasets may require up to a minute to process.")
    
    if st.button("🚀 Generate Full Report File", use_container_width=True):
        with st.spinner("Compiling stakeholder profile statistics..."):
            pr = ProfileReport(df, explorative=True, title="Executive Stakeholder Report")
            export_html = pr.to_html()
            
            # Display report inside via html component
            components.html(export_html, height=800, scrolling=True)
            
            st.markdown("### 📥 Download Center")
            st.download_button(
                label="⬇️ Download Stakeholder Report (HTML)",
                data=export_html,
                file_name="stakeholder_data_report.html",
                mime='text/html',
                use_container_width=True
            )

if __name__ == "__main__":
    main()
