# import packages
import streamlit as st
import pandas as pd
import os
import plotly.express as px
import google.generativeai as genai
from dotenv import load_dotenv
import nltk

nltk.download('stopwords')

# Load environment variables
load_dotenv()

# Initialize Gemini client
def get_api_key():
    """Get API key from Streamlit secrets or .env file"""
    try:
        return st.secrets["GEMINI_API_KEY"]
    except (KeyError, FileNotFoundError):
        return os.getenv("GEMINI_API_KEY")

api_key = get_api_key()
if not api_key:
    st.error("⚠️ GEMINI_API_KEY not found! Please set it in Streamlit secrets or .env file.")
    st.stop()

genai.configure(api_key=api_key)

# Helper function to get dataset path
def get_dataset_path():
    current_dir = os.path.dirname(os.path.abspath(__file__))
    csv_path = os.path.join(current_dir, "data", "customer_reviews.csv")
    return csv_path

# Function to get sentiment using GenAI
@st.cache_data
def get_sentiment(text):
    if not text or pd.isna(text):
        return "Neutral"
    try:
        model = genai.GenerativeModel("gemini-2.5-flash")
        prompt = f"""Classify the sentiment of the following review as exactly one word: Positive, Negative, or Neutral.
        Review: {text}
        Sentiment:"""
        response = model.generate_content(prompt, generation_config={"temperature": 0})
        return response.text.strip()
    except Exception as e:
        st.error(f"API error: {e}")
        return "Neutral"


# 🧠 App UI
st.title("📊 GenAI Sentiment Analysis Dashboard Dolindo")
st.write("This app uses Gemini AI to analyze customer review sentiments. ✨")

col1, col2 = st.columns(2)

with col1:
    if st.button("📥 Load Dataset"):
        try:
            csv_path = get_dataset_path()
            df = pd.read_csv(csv_path)
            st.session_state["df"] = df.head(10)
            st.success("✅ Dataset loaded successfully!")
        except FileNotFoundError:
            st.error("❌ Dataset not found. Please check the file path.")

with col2:
    if st.button("🔍 Analyze Sentiment"):
        if "df" in st.session_state:
            try:
                with st.spinner("⏳ Analyzing sentiment..."):
                    st.session_state["df"]["Sentiment"] = st.session_state["df"]["SUMMARY"].apply(get_sentiment)
                st.success("✅ Sentiment analysis completed!")
            except Exception as e:
                st.error(f"Something went wrong: {e}")
        else:
            st.warning("⚠️ Please load the dataset first.")


# ✅ Display results
if "df" in st.session_state:
    df = st.session_state["df"]

    st.subheader("🧩 Filter by Product")
    product = st.selectbox("Choose a product", ["All Products"] + list(df["PRODUCT"].unique()))

    if product != "All Products":
        filtered_df = df[df["PRODUCT"] == product]
    else:
        filtered_df = df

    st.subheader(f"📄 Reviews for {product}")
    st.dataframe(filtered_df)

    # ✅ If sentiment column exists, show breakdown
    if "Sentiment" in df.columns:
        st.subheader(f"📊 Sentiment Breakdown for {product}")

        sentiment_counts = filtered_df["Sentiment"].value_counts().reset_index()
        sentiment_counts.columns = ["Sentiment", "Count"]

        all_sentiments = ["Negative", "Neutral", "Positive"]
        sentiment_colors = {"Negative": "#ff4444", "Neutral": "#ffa500", "Positive": "#00cc66"}

        complete_sentiment_df = pd.DataFrame({"Sentiment": all_sentiments})
        complete_sentiment_df = complete_sentiment_df.merge(sentiment_counts, on="Sentiment", how="left").fillna(0)
        complete_sentiment_df["Count"] = complete_sentiment_df["Count"].astype(int)

        # 📊 Bar chart
        fig = px.bar(
            complete_sentiment_df,
            x="Sentiment",
            y="Count",
            color="Sentiment",
            color_discrete_map=sentiment_colors,
            title=f"📈 Complete Sentiment Distribution - {product}",
            text="Count"
        )
        fig.update_traces(textposition="outside")
        st.plotly_chart(fig)

        # 🧮 Summary stats
        total_reviews = complete_sentiment_df["Count"].sum()
        col_a, col_b, col_c, col_d = st.columns(4)
        col_a.metric("😊 Positive Reviews", int(complete_sentiment_df.loc[complete_sentiment_df["Sentiment"]=="Positive", "Count"]), f"{(complete_sentiment_df.loc[complete_sentiment_df['Sentiment']=='Positive', 'Count'].sum() / total_reviews * 100 if total_reviews else 0):.1f}%")
        col_b.metric("😐 Neutral Reviews", int(complete_sentiment_df.loc[complete_sentiment_df["Sentiment"]=="Neutral", "Count"]), f"{(complete_sentiment_df.loc[complete_sentiment_df['Sentiment']=='Neutral', 'Count'].sum() / total_reviews * 100 if total_reviews else 0):.1f}%")
        col_c.metric("😡 Negative Reviews", int(complete_sentiment_df.loc[complete_sentiment_df["Sentiment"]=="Negative", "Count"]), f"{(complete_sentiment_df.loc[complete_sentiment_df['Sentiment']=='Negative', 'Count'].sum() / total_reviews * 100 if total_reviews else 0):.1f}%")
        col_d.metric("🧾 Total Reviews", total_reviews)