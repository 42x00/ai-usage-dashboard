"""OpenRouter + HuggingFace Dashboard - Integrated Version"""

import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import pickle
from pathlib import Path

# Configure page
st.set_page_config(
    page_title="AI Usage - Model Analytics",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Define color scheme (from HF dashboard)
COLOR_SCHEME = px.colors.qualitative.Set2

# Load OpenRouter pre-computed data
@st.cache_resource
def load_openrouter_data():
    """Load pre-computed OpenRouter data from disk."""
    try:
        with open('precomputed_data.pkl', 'rb') as f:
            data = pickle.load(f)
        return data
    except FileNotFoundError:
        st.error("❌ OpenRouter data not found. Please run: python precompute_data.py")
        return None
    except Exception as e:
        st.error(f"❌ Error loading OpenRouter data: {e}")
        return None

# Load HuggingFace data
@st.cache_resource
def load_huggingface_data():
    """Load preprocessed HuggingFace data"""
    hf_data_dir = Path("hf_data")  # Use relative path for cloud deployment
    
    # Check if HuggingFace data exists
    time_series_file = hf_data_dir / 'time_series_top100.parquet'
    stats_file = hf_data_dir / 'snapshot_stats.pickle'
    
    if not time_series_file.exists() or not stats_file.exists():
        return None, None, None
    
    try:
        # Load time series data
        time_series = pd.read_parquet(time_series_file)
        
        # Load statistics
        with open(stats_file, 'rb') as f:
            snapshot_stats = pickle.load(f)
        
        # Load daily totals if available
        daily_totals_file = hf_data_dir / 'daily_totals.csv'
        if daily_totals_file.exists():
            daily_totals = pd.read_csv(daily_totals_file)
            daily_totals['date'] = pd.to_datetime(daily_totals['date'])
        else:
            daily_totals = None
        
        return time_series, snapshot_stats, daily_totals
    except Exception as e:
        st.warning(f"Could not load HuggingFace data: {e}")
        return None, None, None

# Helper functions for OpenRouter plots
def create_openrouter_time_series(df, x_col, y_col, color_col, title, log_y=False, top_n=None, days_back=None):
    """Create time series plot for OpenRouter data"""
    if df.empty:
        return go.Figure().add_annotation(text="No data available", showarrow=False)
    
    # Filter for recent period if requested
    if days_back:
        cutoff = df[x_col].max() - timedelta(days=days_back)
        df = df[df[x_col] > cutoff]
    
    # Get top N if requested
    if top_n:
        top_items = df.groupby(color_col)[y_col].sum().nlargest(top_n).index
        df = df[df[color_col].isin(top_items)]
    
    # Sort items by total for consistent ordering
    item_totals = df.groupby(color_col)[y_col].sum().sort_values(ascending=False)
    sorted_items = item_totals.index.tolist()
    
    # Create figure using plotly express
    fig = px.line(df, x=x_col, y=y_col, color=color_col, title=title,
                  log_y=log_y, markers=True,
                  category_orders={color_col: sorted_items})
    
    # Update traces to apply color scheme: first 10 colorful, rest grey
    for i, trace in enumerate(fig.data):
        if i < 10:
            # Keep the default color for first 10
            trace.line.width = 2
            trace.marker.size = 6
        else:
            # Make the rest grey and thinner
            trace.line.color = 'rgba(180, 180, 180, 0.5)'
            trace.line.width = 1
            trace.marker.size = 4
            trace.marker.color = 'rgba(180, 180, 180, 0.5)'
    
    fig.update_layout(
        height=500,
        hovermode='closest',
        template='plotly_white',
        legend=dict(
            orientation="v",
            yanchor="top",
            y=1,
            xanchor="left",
            x=1.02
        )
    )
    
    fig.update_traces(
        hovertemplate='<b>%{fullData.name}</b><br>' +
                      'Date: %{x|%Y-%m-%d}<br>' +
                      'Value: %{y:,.0f}<br>' +
                      '<extra></extra>'
    )
    
    return fig

# HuggingFace plotting functions (adapted from reference)
def filter_by_time_period(data, days=None):
    """Filter HuggingFace data to last N days"""
    if days is None or data is None:
        return data
    
    # Validate days input (following reference implementation)
    if days < 7:
        days = None  # Show all time if less than 7 days
        return data
    
    max_date = data['snapshot_date'].max() if 'snapshot_date' in data.columns else data['date'].max()
    cutoff_date = max_date - timedelta(days=days)
    
    if 'snapshot_date' in data.columns:
        return data[data['snapshot_date'] > cutoff_date]
    else:
        return data[data['date'] > cutoff_date]

def create_hf_time_series_plot(data, metric='daily_downloads', top_n=5, log_scale=False, days_filter=None):
    """Create time series plot for top HuggingFace models - matching OpenRouter style"""
    
    if data is None or data.empty:
        fig = go.Figure()
        fig.add_annotation(text="No HuggingFace data available", showarrow=False)
        return fig
    
    # Handle defaults
    if top_n is None or top_n < 1:
        top_n = 5
    
    # Filter by time period first
    data = filter_by_time_period(data, days_filter)
    
    # For daily downloads, skip the first data point (it's not a true daily value)
    if metric == 'daily_downloads':
        min_date = data['snapshot_date'].min()
        data = data[data['snapshot_date'] > min_date]
    
    # Get top models by total downloads in the filtered period
    top_models = (
        data.groupby('id')['downloadsAllTime']
        .max()
        .nlargest(top_n)
        .index
    )
    
    # Filter data and prepare for plotting
    plot_data = data[data['id'].isin(top_models)].copy()
    
    # Sort models by total for consistent ordering
    model_totals = plot_data.groupby('id')[metric].sum().sort_values(ascending=False)
    sorted_models = model_totals.index.tolist()
    
    # Create figure using plotly express to match OpenRouter style
    fig = px.line(plot_data, x='snapshot_date', y=metric, color='id',
                  title=f"Top {top_n} HuggingFace Models - {metric.replace('_', ' ').title()}",
                  log_y=log_scale, markers=True,
                  category_orders={'id': sorted_models})
    
    # Update traces to apply color scheme: first 10 colorful, rest grey
    for i, trace in enumerate(fig.data):
        # Shorten display names in legend
        model_id = trace.name
        display_name = model_id.split('/')[-1] if '/' in model_id else model_id
        trace.name = display_name[:30]
        
        if i < 10:
            # Keep the default color for first 10
            trace.line.width = 2
            trace.marker.size = 6
        else:
            # Make the rest grey and thinner
            trace.line.color = 'rgba(180, 180, 180, 0.5)'
            trace.line.width = 1
            trace.marker.size = 4
            trace.marker.color = 'rgba(180, 180, 180, 0.5)'
    
    fig.update_layout(
        xaxis_title="Date",
        yaxis_title=metric.replace('_', ' ').title(),
        height=500,
        hovermode='closest',
        template='plotly_white',
        legend=dict(
            orientation="v",
            yanchor="top",
            y=1,
            xanchor="left",
            x=1.02
        )
    )
    
    fig.update_traces(
        hovertemplate='<b>%{fullData.name}</b><br>' +
                      'Date: %{x|%Y-%m-%d}<br>' +
                      f'{metric.replace("_", " ").title()}: %{{y:,.0f}}<br>' +
                      '<extra></extra>'
    )
    
    return fig

def create_hf_owner_time_series_plot(data, metric='daily_downloads', top_n=5, log_scale=False, days_filter=None):
    """Create time series plot aggregated by HuggingFace model owner - matching OpenRouter style"""
    
    if data is None or data.empty:
        fig = go.Figure()
        fig.add_annotation(text="No HuggingFace data available", showarrow=False)
        return fig
    
    # Handle defaults
    if top_n is None or top_n < 1:
        top_n = 5
    
    # Filter by time period
    data = filter_by_time_period(data, days_filter)
    
    # Aggregate by owner and date
    owner_data = (
        data.groupby(['snapshot_date', 'model_owner'])
        .agg({metric: 'sum', 'id': 'nunique'})
        .reset_index()
    )
    
    # For daily downloads, skip the first data point
    if metric == 'daily_downloads':
        min_date = owner_data['snapshot_date'].min()
        owner_data = owner_data[owner_data['snapshot_date'] > min_date]
    
    # Get top owners by total in period
    top_owners = (
        owner_data.groupby('model_owner')[metric]
        .sum()
        .nlargest(top_n)
        .index
    )
    
    # Filter data and prepare for plotting
    plot_data = owner_data[owner_data['model_owner'].isin(top_owners)].copy()
    
    # Sort owners by total for consistent ordering
    owner_totals = plot_data.groupby('model_owner')[metric].sum().sort_values(ascending=False)
    sorted_owners = owner_totals.index.tolist()
    
    # Create figure using plotly express to match OpenRouter style
    fig = px.line(plot_data, x='snapshot_date', y=metric, color='model_owner',
                  title=f"Top {top_n} HuggingFace Owners - {metric.replace('_', ' ').title()}",
                  log_y=log_scale, markers=True,
                  category_orders={'model_owner': sorted_owners})
    
    # Update traces to apply color scheme: first 10 colorful, rest grey
    for i, trace in enumerate(fig.data):
        # Shorten display names in legend if needed
        trace.name = trace.name[:30]
        
        if i < 10:
            # Keep the default color for first 10
            trace.line.width = 2
            trace.marker.size = 6
        else:
            # Make the rest grey and thinner
            trace.line.color = 'rgba(180, 180, 180, 0.5)'
            trace.line.width = 1
            trace.marker.size = 4
            trace.marker.color = 'rgba(180, 180, 180, 0.5)'
        
        # Note: For owner plots, we can't easily add model count to hover without custom data
        # The default hover will show the metric value
    
    fig.update_layout(
        xaxis_title="Date",
        yaxis_title=metric.replace('_', ' ').title(),
        height=500,
        hovermode='closest',
        template='plotly_white',
        legend=dict(
            orientation="v",
            yanchor="top",
            y=1,
            xanchor="left",
            x=1.02
        )
    )
    
    fig.update_traces(
        hovertemplate='<b>%{fullData.name}</b><br>' +
                      'Date: %{x|%Y-%m-%d}<br>' +
                      f'{metric.replace("_", " ").title()}: %{{y:,.0f}}<br>' +
                      '<extra></extra>'
    )
    
    return fig

# Load data
or_data = load_openrouter_data()
hf_time_series, hf_snapshot_stats, hf_daily_totals = load_huggingface_data()

# Main Title
st.title("📊 AI Usage")
st.markdown("*Real-time analytics for AI model usage patterns on OpenRouter and HuggingFace*")

# Sidebar Controls
st.sidebar.title("📊 Dashboard Controls")

# Data Source Info
# st.sidebar.markdown("### 📁 Data Sources")
# if or_data and 'latest_data_date' in or_data:
#     st.sidebar.success(f"OpenRouter: {or_data['latest_data_date'].date()}")
# else:
#     st.sidebar.info("OpenRouter: Data loaded")

# if hf_snapshot_stats:
#     latest_hf = hf_snapshot_stats[-1]['totals']['date']
#     st.sidebar.success(f"HuggingFace: {latest_hf.strftime('%Y-%m-%d')}")
# else:
#     st.sidebar.warning("HuggingFace: No data available")

# st.sidebar.markdown("---")

# View Options
st.sidebar.markdown("### 🎯 View Options")

# Top models control
view_top_n = st.sidebar.checkbox("Limit to top models", value=True)
if view_top_n:
    top_n_models = st.sidebar.number_input(
        "Number of top models", 
        min_value=1, 
        max_value=50, 
        value=5, 
        step=1
    )
else:
    top_n_models = None

# Time period control
st.sidebar.markdown("### 📅 Time Period")
view_recent = st.sidebar.checkbox("Limit time period", value=False)
if view_recent:
    days_back = st.sidebar.number_input(
        "Last N days", 
        min_value=1, 
        max_value=365, 
        value=30, 
        step=1
    )
else:
    days_back = None

# OpenRouter Filters
st.sidebar.markdown("### 🔍 OpenRouter Filters")
or_opensource = st.sidebar.checkbox("Show only open-source models (OR)")
or_by_owner = st.sidebar.checkbox("Aggregate by model owner (OR)")

# Price filter with checkbox pattern like top models and time period
filter_by_price = st.sidebar.checkbox("Filter by price", value=False)
if filter_by_price:
    price_filter_type = st.sidebar.radio(
        "Price filter type",
        ["Top N% most expensive", "Free models only"],
        label_visibility="collapsed"
    )
    
    if price_filter_type == "Top N% most expensive":
        price_percentile = st.sidebar.number_input(
            "Top percentage by price",
            min_value=1,
            max_value=100,
            value=10,
            step=1,
            help="Show models in the top N% by price (e.g., 10 = top 10% most expensive)"
        )
    else:
        price_percentile = None
else:
    price_filter_type = None
    price_percentile = None

# HuggingFace Options
st.sidebar.markdown("### 🤗 HuggingFace Options")
hf_metric = st.sidebar.selectbox(
    "HF Metric",
    ["daily_downloads", "downloadsAllTime", "likes"],
    format_func=lambda x: x.replace('_', ' ').replace('downloadsAllTime', 'Cumulative Downloads').title()
)
hf_by_owner = st.sidebar.checkbox("Aggregate by owner (HF)")

# Display Options
st.sidebar.markdown("### 📈 Display Options")
use_log_scale = st.sidebar.checkbox("Use logarithmic Y-axis")

# Show current filter summary
filter_summary = []
if view_top_n:
    filter_summary.append(f"Top {top_n_models} models")
if view_recent:
    filter_summary.append(f"Last {days_back} days")
if or_opensource:
    filter_summary.append("Open-source only (OR)")
if or_by_owner:
    filter_summary.append("By owner (OR)")
if filter_by_price:
    if price_filter_type == "Top N% most expensive" and price_percentile:
        filter_summary.append(f"Top {price_percentile}% by price")
    elif price_filter_type == "Free models only":
        filter_summary.append("Free models only")
if hf_by_owner:
    filter_summary.append("By owner (HF)")

if filter_summary:
    st.info(f"**Active filters:** {' • '.join(filter_summary)}")

# OpenRouter Section
st.header("📊 OpenRouter Models")
st.markdown("---")

# Figure 1: OpenRouter Tokens
st.subheader("📊 Token Usage by Model")

if or_data and 'daily_tokens' in or_data:
    token_data = or_data['daily_tokens'].copy()
    
    # Apply filters
    if or_opensource and 'opensource_models' in or_data:
        token_data = token_data[token_data['model_permaslug'].isin(or_data['opensource_models'])]
    
    if or_by_owner and 'model_owners' in or_data:
        token_data['owner'] = token_data['model_permaslug'].map(or_data['model_owners']).fillna('Other')
        token_data = token_data.groupby(['date', 'owner'])['total_tokens'].sum().reset_index()
        color_col = 'owner'
    else:
        color_col = 'model_permaslug'
    
    # Apply price filter
    if filter_by_price:
        if price_filter_type == "Top N% most expensive" and price_percentile and 'model_pricing' in or_data:
            # Calculate the threshold based on user-specified percentile
            # For top N%, we need the (100-N)th percentile as threshold
            threshold_percentile = 100 - price_percentile
            
            # Get all prices to calculate percentile
            all_prompt_prices = or_data['model_pricing']['prompt_price_per_token'].dropna()
            all_completion_prices = or_data['model_pricing']['completion_price_per_token'].dropna()
            all_prices = pd.concat([all_prompt_prices, all_completion_prices])
            
            if len(all_prices) > 0:
                threshold = np.percentile(all_prices, threshold_percentile)
                high_price_models = or_data['model_pricing'][
                    (or_data['model_pricing']['prompt_price_per_token'] > threshold) |
                    (or_data['model_pricing']['completion_price_per_token'] > threshold)
                ]['model_permaslug'].unique()
                token_data = token_data[token_data['model_permaslug'].isin(high_price_models)]
        
        elif price_filter_type == "Free models only" and 'free_models' in or_data:
            token_data = token_data[token_data['model_permaslug'].isin(or_data['free_models'])]
    
    fig1 = create_openrouter_time_series(
        token_data, 'date', 'total_tokens', color_col,
        "Daily Token Usage (OpenRouter)",
        log_y=use_log_scale,
        top_n=top_n_models if view_top_n else None,
        days_back=days_back if view_recent else None
    )
    st.plotly_chart(fig1, use_container_width=True)
    st.caption("Data: OpenRouter API • Token count includes both prompt tokens (input) and completion tokens (output)")
else:
    st.warning("No OpenRouter token data available")

# Figure 2: OpenRouter Revenue
st.subheader("💰 Token Revenue by Model")

if or_data and 'daily_revenue' in or_data:
    revenue_data = or_data['daily_revenue'].copy()
    
    # Apply same filters as tokens
    if or_opensource and 'opensource_models' in or_data:
        revenue_data = revenue_data[revenue_data['model_permaslug'].isin(or_data['opensource_models'])]
    
    if or_by_owner and 'model_owners' in or_data:
        revenue_data['owner'] = revenue_data['model_permaslug'].map(or_data['model_owners']).fillna('Other')
        revenue_data = revenue_data.groupby(['date', 'owner'])['revenue'].sum().reset_index()
        color_col = 'owner'
    else:
        color_col = 'model_permaslug'
    
    # Apply price filter
    if filter_by_price:
        if price_filter_type == "Top N% most expensive" and price_percentile and 'model_pricing' in or_data:
            # Calculate the threshold based on user-specified percentile
            # For top N%, we need the (100-N)th percentile as threshold
            threshold_percentile = 100 - price_percentile
            
            # Get all prices to calculate percentile
            all_prompt_prices = or_data['model_pricing']['prompt_price_per_token'].dropna()
            all_completion_prices = or_data['model_pricing']['completion_price_per_token'].dropna()
            all_prices = pd.concat([all_prompt_prices, all_completion_prices])
            
            if len(all_prices) > 0:
                threshold = np.percentile(all_prices, threshold_percentile)
                high_price_models = or_data['model_pricing'][
                    (or_data['model_pricing']['prompt_price_per_token'] > threshold) |
                    (or_data['model_pricing']['completion_price_per_token'] > threshold)
                ]['model_permaslug'].unique()
                revenue_data = revenue_data[revenue_data['model_permaslug'].isin(high_price_models)]
        
        elif price_filter_type == "Free models only" and 'free_models' in or_data:
            revenue_data = revenue_data[revenue_data['model_permaslug'].isin(or_data['free_models'])]
    
    fig2 = create_openrouter_time_series(
        revenue_data, 'date', 'revenue', color_col,
        "Daily Revenue (OpenRouter)",
        log_y=use_log_scale,
        top_n=top_n_models if view_top_n else None,
        days_back=days_back if view_recent else None
    )
    st.plotly_chart(fig2, use_container_width=True)
    st.caption("Data: OpenRouter API • Revenue = (prompt tokens × prompt price per token) + (completion tokens × completion price per token)")
else:
    st.warning("No OpenRouter revenue data available")

# HuggingFace Section
st.markdown("---")
st.header("🤗 HuggingFace Models")
st.markdown("---")

# Figure 3: HuggingFace Downloads
st.subheader("📥 Open-Source Model Downloads")

if hf_time_series is not None:
    # Follow the reference implementation for handling top_n
    # If checkbox is unchecked, top_n_models will be None, so we use a reasonable default
    if view_top_n and top_n_models is not None:
        hf_top_n = top_n_models
    else:
        # When not limiting, still use a reasonable number for visualization clarity
        hf_top_n = 10  # Or could be None to show all, but that might be too cluttered
    
    if hf_by_owner:
        fig3 = create_hf_owner_time_series_plot(
            hf_time_series, 
            metric=hf_metric,
            top_n=hf_top_n,
            log_scale=use_log_scale,
            days_filter=days_back if view_recent else None
        )
    else:
        fig3 = create_hf_time_series_plot(
            hf_time_series,
            metric=hf_metric,
            top_n=hf_top_n,
            log_scale=use_log_scale,
            days_filter=days_back if view_recent else None
        )
    
    st.plotly_chart(fig3, use_container_width=True)
    st.caption("Data: HuggingFace weekly snapshots (2025) • Download counts from model cards • Daily downloads calculated as difference between consecutive snapshots")
    
    # Show HuggingFace statistics
    if hf_snapshot_stats:
        col1, col2, col3 = st.columns(3)
        latest_stats = hf_snapshot_stats[-1]
        
        with col1:
            st.metric("HF Total Models", f"{latest_stats['totals']['model_count']:,}")
        
        with col2:
            total_dl = latest_stats['totals']['total_downloads']
            if total_dl > 1e9:
                st.metric("HF Total Downloads", f"{total_dl/1e9:.1f}B")
            else:
                st.metric("HF Total Downloads", f"{total_dl/1e6:.1f}M")
        
        with col3:
            st.metric("HF Snapshots", f"{len(hf_snapshot_stats)} weeks")
else:
    st.info("""
    📋 **HuggingFace Data Not Available**
    
    The HuggingFace data files could not be loaded. Please check that the following files exist:
       - `hf_data/time_series_top100.parquet`
       - `hf_data/snapshot_stats.pickle`
       - `hf_data/daily_totals.csv` (optional)
    """)

# Footer with summary statistics
st.markdown("---")

# Show combined summary statistics
if or_data and 'daily_tokens' in or_data:
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        or_models = or_data['daily_tokens']['model_permaslug'].nunique()
        st.metric("OpenRouter Models", f"{or_models:,}")
    
    with col2:
        if 'opensource_models' in or_data:
            os_count = len(or_data['opensource_models'])
            st.metric("Open Source (OR)", f"{os_count:,}")
    
    with col3:
        date_range = or_data['daily_tokens']['date'].max() - or_data['daily_tokens']['date'].min()
        st.metric("Days of OR Data", f"{date_range.days:,}")
    
    with col4:
        total_tokens = or_data['daily_tokens']['total_tokens'].sum()
        if total_tokens > 1e12:
            st.metric("Total OR Tokens", f"{total_tokens/1e12:.1f}T")
        elif total_tokens > 1e9:
            st.metric("Total OR Tokens", f"{total_tokens/1e9:.1f}B")
        else:
            st.metric("Total OR Tokens", f"{total_tokens/1e6:.1f}M")

st.markdown(
    """
    <div style='text-align: center; color: gray; font-size: 12px; margin-top: 20px;'>
    AI Usage - Tracking model usage patterns and analytics<br>
    OpenRouter: API usage data with token counts and revenue calculations<br>
    HuggingFace: Weekly snapshots of model downloads and usage metrics<br>
    Visualization style inspired by <a href="https://andreyfradkin.com/assets/demandforllm.pdf">Andrey's paper</a>
    </div>
    """,
    unsafe_allow_html=True
)
