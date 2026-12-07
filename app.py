import streamlit as st
import plotly.express as px
import pandas as pd
from model import load_data, forecast, inventory

st.set_page_config(page_title="DemandIQ", layout="wide")
st.title("DemandIQ | Retail planning")
st.caption("Synthetic retail data for demonstration, not a commercial forecast.")
data=load_data()
sku=st.sidebar.selectbox("Product", sorted(data.sku.unique()))
history=data[data.sku==sku]
horizon=st.sidebar.slider("Forecast days",7,60,28)
lead=st.sidebar.slider("Supplier lead time",1,30,7)
stock=st.sidebar.number_input("Units on hand",min_value=0,value=100)
future, metrics, uncertainty=forecast(history,max(horizon,lead))
plan=inventory(future.forecast.iloc[:lead].mean(),uncertainty,lead,stock)
a,b,c=st.columns(3)
a.metric("Safety stock",plan["safety_stock"])
b.metric("Reorder point",plan["reorder_point"])
c.metric("Suggested order",plan["suggested_order"])
chart=pd.concat([history[["date","units"]].rename(columns={"units":"units"}).assign(series="Actual"),future.iloc[:horizon].rename(columns={"forecast":"units"}).assign(series="Forecast")])
st.plotly_chart(px.line(chart,x="date",y="units",color="series"),use_container_width=True)
st.subheader("Chronological holdout evaluation")
st.dataframe(pd.DataFrame(metrics).T)
st.download_button("Export forecast",future.iloc[:horizon].to_csv(index=False),"forecast.csv")
