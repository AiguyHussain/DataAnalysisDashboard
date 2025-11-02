import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from chatbot import Chatbot


st.set_page_config(page_title="Data Analysis Dashboard", layout="wide")
st.title("Hussain Data Analysis and Visualization Dashboard")
st.write("Upload a CSV file to explore your dataset")


st.sidebar.header("Navigation & Upload")
menu = st.sidebar.radio("Select Page", ["Data Summary", "Visualization", "Missing Data", "Download Report", "Chatbot", "About"])
uploaded_file = st.sidebar.file_uploader("Upload your CSV file", type=["csv"])


if "df" not in st.session_state:
    st.session_state.df = None

if uploaded_file:
    if st.session_state.df is None or uploaded_file.name != st.session_state.get("uploaded_name"):
        df = pd.read_csv(uploaded_file)
        st.session_state.df = df.copy()
        st.session_state.uploaded_name = uploaded_file.name
        st.sidebar.success(f"File uploaded! Rows: {df.shape[0]} | Columns: {df.shape[1]}")
    else:
        df = st.session_state.df.copy()

    # Categorical encoding
    cat_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()
    if len(cat_cols) > 0:
        st.sidebar.subheader("Categorical Encoding")
        selected_cols = st.sidebar.multiselect("Select column(s) to convert", cat_cols)
        if st.sidebar.button("Convert Selected Columns"):
            for c in selected_cols:
                df[c] = df[c].astype('category').cat.codes
            st.session_state.df = df
            st.sidebar.success(f"Converted {len(selected_cols)} column(s)!")
    else:
        st.sidebar.info("No categorical columns found.")
else:
    st.sidebar.warning("Please upload a CSV file to continue.")

df = st.session_state.df


if menu == "Data Summary":
    st.header("📊 Dataset Overview")

    if df is None:
        st.warning("No file uploaded yet.")
    else:
        st.subheader("👀 Data Preview")
        st.dataframe(df.head(10), use_container_width=True)

        st.subheader("📌 Quick Summary")
        col1, col2, col3 = st.columns(3)
        col1.metric("Total Rows", df.shape[0])
        col2.metric("Total Columns", df.shape[1])
        col3.metric("Missing Values", df.isnull().sum().sum())

        st.subheader("🧩 Column Types")
        st.dataframe(pd.DataFrame({
            "Column Name": df.columns,
            "Data Type": df.dtypes.values
        }), use_container_width=True)

        st.subheader("📈 Descriptive Statistics")
        desc = df.describe(include='all').transpose().drop(columns=['top', 'freq'], errors='ignore')
        st.dataframe(desc.style.background_gradient(cmap="Blues").format(precision=2), use_container_width=True)

        st.subheader("💡 Insights")
        num_cols = df.select_dtypes(include=np.number).columns

        if len(num_cols) > 0:
            st.write("- Numeric columns:", len(num_cols))
            st.write("- Categorical columns:", len(df.columns) - len(num_cols))
            st.write("- Highest mean:", desc['mean'].idxmax() if 'mean' in desc else "N/A")
            st.write("- Largest range:", (desc['max'] - desc['min']).idxmax() if 'max' in desc and 'min' in desc else "N/A")
        else:
            st.info("No numeric columns found.")


elif menu == "Visualization":
    st.header("📊 Data Visualization")

    if df is None:
        st.warning("No file uploaded yet.")
    else:
        num_cols = df.select_dtypes(include=np.number).columns.tolist()

        if len(num_cols) == 0:
            st.warning("No numeric columns found. Try encoding categorical columns first.")
        else:
            sns.set_style("whitegrid")
            plot_type = st.sidebar.selectbox("Choose a plot type", ["Histogram", "Box Plot", "Heatmap", "Scatter Plot", "Pairplot"])

            if plot_type == "Histogram":
                col = st.selectbox("Select column", num_cols)
                bins = st.slider("Number of bins", 5, 100, 20)
                fig, ax = plt.subplots()
                ax.hist(df[col].dropna(), bins=bins, color='skyblue', edgecolor='black')
                ax.set_title("Histogram of " + col)
                st.pyplot(fig)

            elif plot_type == "Box Plot":
                col = st.selectbox("Select column", num_cols)
                fig, ax = plt.subplots()
                sns.boxplot(x=df[col], ax=ax, color='lightcoral')
                ax.set_title("Box Plot of " + col)
                st.pyplot(fig)

            elif plot_type == "Heatmap":
                fig, ax = plt.subplots(figsize=(8, 5))
                sns.heatmap(df[num_cols].corr(), annot=True, cmap="coolwarm", ax=ax)
                ax.set_title("Correlation Heatmap")
                st.pyplot(fig)

            elif plot_type == "Scatter Plot":
                x = st.selectbox("X-axis", num_cols)
                y = st.selectbox("Y-axis", [c for c in num_cols if c != x])
                fig, ax = plt.subplots()
                sns.scatterplot(x=df[x], y=df[y], ax=ax, color='seagreen')
                ax.set_title(x + " vs " + y)
                st.pyplot(fig)

            elif plot_type == "Pairplot":
                selected = st.multiselect("Select columns", num_cols, default=num_cols[:3])
                if len(selected) < 2:
                    st.info("Select at least two columns.")
                else:
                    st.pyplot(sns.pairplot(df[selected].dropna()))


elif menu == "Missing Data":
    st.header("🧩 Missing Data Analysis")

    if df is None:
        st.warning("No file uploaded yet.")
    else:
        st.subheader("Missing Values Summary")
        missing = df.isnull().sum()
        st.dataframe(pd.DataFrame({
            "Missing Values": missing,
            "Percent (%)": (missing / len(df)) * 100
        }))

        st.subheader("Heatmap of Missing Data")
        fig, ax = plt.subplots(figsize=(8, 5))
        sns.heatmap(df.isnull(), cbar=False, cmap='viridis', ax=ax)
        st.pyplot(fig)

        st.subheader("Handle Missing Data")
        option = st.radio("Select operation", ["None", "Drop rows with missing values", "Fill missing with mean", "Fill a specific column"])

        if option == "Drop rows with missing values":
            if st.button("Confirm Drop"):
                df.dropna(inplace=True)
                st.session_state.df = df
                st.success("Rows with missing values dropped successfully!")

        elif option == "Fill missing with mean":
            if st.button("Confirm Fill with Mean"):
                for c in df.select_dtypes(include=np.number).columns:
                    df[c].fillna(df[c].mean(), inplace=True)
                st.session_state.df = df
                st.success("Missing numeric values filled with mean successfully!")

        elif option == "Fill a specific column":
            column = st.selectbox("Select column", df.columns)
            value = st.text_input("Value to fill:")
            if st.button("Fill now"):
                df[column].fillna(value, inplace=True)
                st.session_state.df = df
                st.success(f"'{column}' filled with '{value}' successfully!")


elif menu == "Download Report":
    st.header("📄 Download Summary Report")

    if df is None:
        st.warning("No file uploaded yet.")
    else:
        report = df.describe(include='all').transpose()
        st.download_button("Download Report as CSV", data=report.to_csv().encode('utf-8'),
                           file_name="report.csv", mime="text/csv")
        st.dataframe(report)


elif menu == "Chatbot":
    st.header("🤖 Project Chatbot Assistant")
    st.write("Ask me anything about this dashboard or data analysis basics.")

    if "chatbot" not in st.session_state:
        st.session_state.chatbot = Chatbot()

    user_input = st.text_input("Type your question here:")

    if st.button("Ask"):
        if user_input.strip() == "":
            st.warning("Please enter a question.")
        else:
            with st.spinner("Thinking..."):
                response = st.session_state.chatbot.get_response(user_input)
            st.write("**Chatbot:**")
            st.info(response)


elif menu == "About":
    st.header("ℹ️ About this Dashboard")
    st.markdown("""
    Made with **Python** and **Streamlit** for a hackathon project.

    ### Features:
    - Upload CSV files and preview data  
    - View statistics and summaries  
    - Convert categorical to numeric  
    - Visualize data (histogram, heatmap, box plot, etc.)  
    - Handle missing data with confirmation steps  
    - Download summary report  
    - Integrated chatbot support  
    """)
