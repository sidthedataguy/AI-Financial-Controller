import streamlit as st
import duckdb
import pandas as pd
import ollama

# Page Config
st.set_page_config(page_title="AI Financial Controller", layout="wide")
st.title("🛡️ AI Financial Controller")
st.subheader("Azure Cost Optimization Dashboard")

# 1. Data Ingestion (DuckDB)
def load_data():
    con = duckdb.connect()
    # Looking for the file in the root directory
    file_path = 'azure_export.csv' 
    
    # We load the full dataframe first
    df = con.execute(f"SELECT * FROM '{file_path}'").df()
    
    # Convert Date column to datetime to ensure proper sorting in charts
    if 'Date' in df.columns:
        df['Date'] = pd.to_datetime(df['Date'])
    
    # Extract anomalies based on the Azure column names from your image
    # Using a $1.00 threshold for spikes
    query = f"""
        SELECT 
            ResourceName as ResourceID, 
            CostInBillingCurrency as Cost, 
            MeterCategory as UsageType,
            Date,
            ResourceLocation
        FROM '{file_path}' 
        WHERE CostInBillingCurrency > 10.0
    """
    anomalies = con.execute(query).df()
    
    return df, anomalies

# 2. AI Analysis Logic (Streaming)
def get_ai_reasoning_stream(row):
    prompt = f"""
    Analyze this Azure cost spike:
    - Resource: {row['ResourceID']}
    - Cost: ${row['Cost']}
    - Service Category: {row['UsageType']}
    - Location: {row['ResourceLocation']}
    
    As an Azure expert, explain why this spike might have happened and 
    suggest one specific architectural fix (e.g., specific scaling settings or instance types).
    """
    return ollama.generate(model='llama3.2:1b', prompt=prompt, stream=True)

# --- Main Dashboard Execution ---
try:
    df, anomalies = load_data()

    # Top Row: Metrics (Using Azure Column Names)
    col1, col2 = st.columns(2)
    total_spend = df['CostInBillingCurrency'].sum()
    col1.metric("Total Spend", f"${total_spend:,.2f}")
    col2.metric("Anomalies Detected", len(anomalies))

    # Main Chart
    st.write("### Daily Spending Trend")
    # Grouping by Date to show daily totals
    chart_data = df.groupby('Date')['CostInBillingCurrency'].sum()
    st.line_chart(chart_data)

    # Anomalies & Reasoning Cards
    st.write("### 🚨 Detected Anomalies")

    if not anomalies.empty:
        for index, row in anomalies.iterrows():
            # Using index in the key to ensure uniqueness
            with st.expander(f"⚠️ SPIKE: {row['ResourceID']} ({row['Date'].strftime('%Y-%m-%d')})"):
                st.write(f"**Amount:** ${row['Cost']:.4f} | **Category:** {row['UsageType']} | **Region:** {row['ResourceLocation']}")
                
                if st.button(f"Generate Reasoning", key=f"btn_{index}"):
                    container = st.empty() 
                    full_response = ""
                    
                    for chunk in get_ai_reasoning_stream(row):
                        full_response += chunk['response']
                        container.info(full_response + "▌") 
                    
                    container.info(full_response) 
    else:
        st.success("No anomalous spending detected above the $10.00 threshold.")

except Exception as e:
    st.error(f"Error loading azure_export.csv: {e}")
    st.info("Ensure 'azure_export.csv' is in the same folder as this script and has a 'CostInBillingCurrency' column.")