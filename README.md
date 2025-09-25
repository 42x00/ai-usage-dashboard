# AI Model Usage Dashboard

An interactive dashboard tracking AI model usage patterns on OpenRouter, providing insights into token consumption, revenue, and model performance trends.

## 🚀 Live Demo

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://your-app-name.streamlit.app)

## 📊 Features

- **Real-time Usage Tracking**: Monitor daily token usage across 290+ AI models
- **Revenue Analytics**: Track revenue generation by model with detailed pricing breakdowns
- **Interactive Visualizations**: 
  - Time series charts with customizable date ranges
  - Model comparison views
  - Owner/provider aggregation
- **Advanced Filtering**:
  - Filter by open-source vs proprietary models
  - Price-based filtering (top N% by cost or free models only)
  - Time period selection
  - Top N models display

## 📈 Data Coverage

- **Date Range**: July 8, 2025 - August 21, 2025
- **Models Tracked**: 293 unique models
- **Total Tokens Processed**: Over 1.5 trillion tokens
- **Data Sources**: OpenRouter API usage statistics

## 🎯 Key Metrics

### Top Models by Usage
1. **Anthropic Claude-4 Sonnet**: 416.7T tokens
2. **Google Gemini 2.0 Flash**: 243.7T tokens  
3. **Google Gemini 2.5 Flash**: 227.3T tokens
4. **DeepSeek Chat v3**: 157.0T tokens
5. **Google Gemini 2.5 Pro**: 132.3T tokens

## 🛠️ Technology Stack

- **Frontend**: Streamlit
- **Visualization**: Plotly
- **Data Processing**: Pandas, NumPy
- **Data Storage**: Parquet files for efficient data loading

## 📝 Dashboard Controls

### View Options
- **Limit to top models**: Show only the top N models by usage
- **Number of top models**: Adjustable from 1-50

### Time Period
- **Limit time period**: Focus on recent data
- **Last N days**: View data from the last N days

### OpenRouter Filters
- **Show only open-source models**: Filter to open-source models only
- **Aggregate by model owner**: Group models by their parent organization
- **Filter by price**: Show expensive models or free models only

### Display Options
- **Logarithmic Y-axis**: Toggle between linear and log scale

## 🎨 Visualization Details

### Color Scheme
- **First 10 items**: Unique colors with thicker lines
- **Items 11+**: Grey color with thinner lines for visual hierarchy

### Legend Positioning
- Positioned on the right side to avoid overlapping with data

## 📦 Data Format

The dashboard uses precomputed data stored in:
- `precomputed_data.pkl`: Complete dataset with all metrics
- `daily_tokens.parquet`: Token usage time series
- `daily_revenue.parquet`: Revenue calculations

## 🔍 Calculation Details

- **Token Count**: Includes both prompt tokens (input) and completion tokens (output)
- **Revenue**: (prompt tokens × prompt price per token) + (completion tokens × completion price per token)

## 📚 Citation

Visualization style inspired by [Andrey Fradkin's research on LLM demand](https://andreyfradkin.com/assets/demandforllm.pdf)

## 📄 License

MIT License

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## 📧 Contact

For questions or feedback, please open an issue on GitHub.
