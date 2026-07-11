import streamlit as st
import pandas as pd
import plotly.express as px
import pickle
import plotly.graph_objects as go


# ==========================================================
# PAGE CONFIG
# ==========================================================

st.set_page_config(
    page_title="Multi-Brand Marketing Campaign Performance Analysis",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==========================================================
# CUSTOM CSS (BLUE THEME)
# ==========================================================

st.markdown("""
<style>

.main{
    background-color:#F4F8FC;
}

[data-testid="stSidebar"]{
    background:#0B5ED7;
}

[data-testid="stSidebar"] *{
    color:white;
}

h1,h2,h3{
    color:#0B5ED7;
    font-weight:bold;
}

div[data-testid="metric-container"]{
    background:white;
    border-radius:12px;
    padding:15px;
    border-left:6px solid #0B5ED7;
    box-shadow:0px 3px 12px rgba(0,0,0,0.15);
}

.stButton>button{
    background:#0B5ED7;
    color:white;
    border-radius:10px;
    height:45px;
    width:100%;
    font-weight:bold;
}

.stButton>button:hover{
    background:#084298;
    color:white;
}

</style>
""",unsafe_allow_html=True)

# ==========================================================
# LOAD DATA
# ==========================================================

@st.cache_data
def load_data():
    return pd.read_csv("finaled_campaign_dataset.csv")

df = load_data()

# ==========================================================
# LOAD MODELS
# ==========================================================

try:

# Revenue model
    with open("models/revenue_model.pkl", "rb") as f:
            revenue_model = pickle.load(f)

    with open("models/revenue_feature_columns.pkl", "rb") as f:
        revenue_feature_columns = pickle.load(f)

# Profit/Loss model
    with open("models/profit_loss_model.pkl2", "rb") as f:
        profit_model = pickle.load(f)

    with open("models/profit_feature_columns.pkl2", "rb") as f:
        profit_feature_columns = pickle.load(f)

except:
    pass

# ==========================================================
# SIDEBAR
# ==========================================================

st.sidebar.image(
    "https://img.icons8.com/color/96/combo-chart.png",
    width=80
)

st.sidebar.title("AI Campaign")

page = st.sidebar.radio(
    "Navigation",
    [
        "🏠 Dashboard",
        "💰 Revenue Prediction",
        "📈 Profit/Loss Prediction",
        "📊 Model Insights",
        
    ]
)

# ==========================================================
# DASHBOARD
# ==========================================================

if page=="🏠 Dashboard":

    st.title("📊 Multi-Brand Marketing Campaign Performance Analysis")

    st.write(
        "Analyze marketing campaigns using Machine Learning."
    )

    st.divider()

    # ---------------- KPI ----------------

    total_campaigns=len(df)

    avg_revenue=df["revenue"].mean()

    avg_roi=df["roi"].mean()

    r2_score=97.00

    accuracy=95.01

    c1,c2,c3,c4,c5=st.columns(5)

    c1.metric("Campaigns",f"{total_campaigns:,}")

    c2.metric("Avg Revenue",f"₹{avg_revenue:,.0f}")

    c3.metric("Avg ROI",f"{avg_roi:.2f}%")

    c4.metric("Decision Tree R²",f"{r2_score:.2f}%")

    c5.metric("XGBoost Accuracy",f"{accuracy:.2f}%")

    st.divider()

    # ---------------- Revenue ----------------

    col1,col2=st.columns(2)

    with col1:

        st.subheader("Revenue Distribution")

        fig=px.histogram(
            df,
            x="revenue",
            nbins=40,
            color_discrete_sequence=["#0B5ED7"]
        )

        st.plotly_chart(fig,use_container_width=True)

    # ---------------- Profit Loss ----------------

    with col2:

        st.subheader("Profit vs Loss")

        status=df["profit_flag"].replace(
            {
                1:"Profit",
                0:"Loss"
            }
        )

        pie_df=status.value_counts().reset_index()

        pie_df.columns=["Status","Count"]

        fig=px.pie(
            pie_df,
            names="Status",
            values="Count",
            hole=.55,
            color="Status",
            color_discrete_map={
                "Profit":"green",
                "Loss":"red"
            }
        )

        st.plotly_chart(fig,use_container_width=True)

    st.divider()

    # ---------------- Campaign Type ----------------

    col1,col2=st.columns(2)

    with col1:

        st.subheader("Campaign Type")

        fig=px.bar(
            df["campaign_type"].value_counts().reset_index(),
            x="campaign_type",
            y="count",
            color="count",
            color_continuous_scale="Blues"
        )

        st.plotly_chart(fig,use_container_width=True)

    # ---------------- Channel ----------------

    with col2:

        st.subheader("Marketing Channels")

        channel_cols=[
            "channel_used_email",
            "channel_used_facebook",
            "channel_used_google",
            "channel_used_instagram",
            "channel_used_whatsapp",
            "channel_used_youtube"
        ]

        channel_sum=df[channel_cols].sum()

        channel_df=pd.DataFrame({

            "Channel":[
                "Email",
                "Facebook",
                "Google",
                "Instagram",
                "WhatsApp",
                "YouTube"
            ],

            "Campaigns":channel_sum.values

        })

        fig=px.bar(
            channel_df,
            x="Channel",
            y="Campaigns",
            color="Channel"
        )

        st.plotly_chart(fig,use_container_width=True)

    st.divider()

    # ---------------- Language ----------------

    st.subheader("Language Distribution")

    lang_cols=[
        "language_Bengali",
        "language_English",
        "language_Hindi",
        "language_Tamil"
    ]

    lang=df[lang_cols].sum()

    lang_df=pd.DataFrame({

        "Language":[
            "Bengali",
            "English",
            "Hindi",
            "Tamil"
        ],

        "Campaigns":lang.values

    })

    fig=px.pie(
        lang_df,
        names="Language",
        values="Campaigns",
        hole=.45
    )

    st.plotly_chart(fig,use_container_width=True)

    st.divider()

    st.subheader("Recent Campaigns")

    st.dataframe(
        df.head(10),
        use_container_width=True
    )
# ==========================================================
# REVENUE PREDICTION
# ==========================================================

elif page == "💰 Revenue Prediction":

    st.title("💰 Revenue Prediction")
    st.markdown("Predict campaign revenue using the **Decision Tree Regressor**.")

    st.divider()

    col1, col2 = st.columns(2)

    with col1:

        campaign_map = {
            "Awareness": 0,
            "Conversion": 1,
            "Retention": 2,
            "Branding": 3,
            "Promotional": 4
}


        audience_map = {
        "Adults": 0,
        "Students": 1,
        "Professionals": 2,
        "Teenagers": 3,
        "Senior Citizens": 4
}

        segment_map = {
        "New Customers": 0,
        "Existing Customers":1,
        "Premium Customers": 2,
        "VIP Customers": 3,
        "Loyal Customers": 4
}

        campaign_type_display = st.selectbox(
        "Campaign Type",
        list(campaign_map.keys()),
        key="rev_campaign"
)

        target_audience_display = st.selectbox(
        "Target Audience",
        list(audience_map.keys()),
        key="rev_target"
)

        customer_segment_display = st.selectbox(
        "Customer Segment",
        list(segment_map.keys()),
        key="rev_customer"
)

        campaign_type = campaign_map[campaign_type_display]
        target_audience = audience_map[target_audience_display]
        customer_segment = segment_map[customer_segment_display]

        duration = st.number_input(
            "Campaign Duration (Days)",
            min_value=1,
            value=30,
            key="rev_duration"
        )

        engagement_score = st.slider(
            "Engagement Score",
            0,
            100,
            50,
            key="rev_engagement"
        )

    with col2:

        impressions = st.number_input(
            "Impressions",
            min_value=1,
            value=100000,
            key="rev_impressions"
        )

        clicks = st.number_input(
            "Clicks",
            min_value=1,
            value=5000,
            key="rev_clicks"
        )

        leads = st.number_input(
            "Leads",
            min_value=0,
            value=500,
            key="rev_leads"
        )

        conversions = st.number_input(
            "Conversions",
            min_value=0,
            value=100,
            key="rev_conversion"
        )

        acquisition_cost = st.number_input(
            "Acquisition Cost (₹)",
            min_value=1.0,
            value=50000.0,
            key="rev_cost"
        )

    st.subheader("Marketing Channels")

    selected_channels = st.multiselect(
        "Select Channels",
        [
            "email",
            "facebook",
            "google",
            "instagram",
            "whatsapp",
            "youtube"
        ],
        key="rev_channels"
    )

    language = st.selectbox(
        "Language",
        [
            "Bengali",
            "English",
            "Hindi",
            "Tamil"
        ],
        key="rev_language"
    )

    st.divider()

    if st.button("Predict Revenue", key="predict_revenue"):

        data = {}

        data["campaign_type"] = campaign_type
        data["target_audience"] = target_audience
        data["customer_segment"] = customer_segment

        # Numerical Features
        data["duration"] = duration
        data["impressions"] = impressions
        data["clicks"] = clicks
        data["leads"] = leads
        data["conversions"] = conversions
        data["acquisition_cost"] = acquisition_cost
        data["engagement_score"] = engagement_score

        # Derived Features
        ctr = (clicks / impressions) * 100 if impressions > 0 else 0
        conversion_rate = (conversions / clicks) * 100 if clicks > 0 else 0
        cost_per_click = acquisition_cost / clicks if clicks > 0 else 0

        # IMPORTANT:
        # Your trained model expects ROI as a feature.
        # Since ROI depends on revenue, we set it to 0.
        # Retraining the model without ROI is recommended.
        data["roi"] = 0
        data["ctr"] = ctr
        data["conversion_rate"] = conversion_rate
        data["cost_per_click"] = cost_per_click

        # Channel Encoding
        channels = [
            "email",
            "facebook",
            "google",
            "instagram",
            "whatsapp",
            "youtube"
        ]

        for ch in channels:
            data[f"channel_used_{ch}"] = 1 if ch in selected_channels else 0

        # Language Encoding
        languages = [
            "Bengali",
            "English",
            "Hindi",
            "Tamil"
        ]

        for lang in languages:
            data[f"language_{lang}"] = 1 if lang == language else 0

        # Create Input DataFrame
        input_df = pd.DataFrame([data])

        input_df = input_df.reindex(columns=revenue_feature_columns, fill_value=0)

        # Predict Revenue
        revenue = revenue_model.predict(input_df)[0]

        # Calculate Profit
        profit = revenue - acquisition_cost

        # Calculate ROI
        roi = (profit / acquisition_cost) * 100 if acquisition_cost > 0 else 0

        st.success("Prediction Completed Successfully!")

        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric(
                "💰 Predicted Revenue",
                f"₹ {revenue:,.2f}"
            )

        with col2:
            if profit >= 0:
                st.metric(
                    "🟢 Profit",
                    f"₹ {profit:,.2f}"
                )
            else:
                st.metric(
                    "🔴 Loss",
                    f"₹ {abs(profit):,.2f}"
                )

        with col3:
            st.metric(
                "📈 ROI",
                f"{roi:.2f}%"
            )

        st.divider()

        st.subheader("Prediction Summary")

        st.info(f"""
**Campaign Type:** {campaign_type}

**Target Audience:** {target_audience}

**Customer Segment:** {customer_segment}

**Predicted Revenue:** ₹{revenue:,.2f}

**Profit/Loss:** ₹{profit:,.2f}

**ROI:** {roi:.2f}%
""")
# ==========================================================
# PROFIT / LOSS PREDICTION
# ==========================================================

elif page == "📈 Profit/Loss Prediction":

    import os
    import pickle
    import pandas as pd

    st.title("📈 Profit / Loss Prediction")
    st.write("Predict whether the campaign will result in Profit or Loss.")

    # Load Model
    model = pickle.load(open(os.path.join("models", "profit_loss_model.pkl2"), "rb"))
    feature_columns = pickle.load(open(os.path.join("models", "profit_feature_columns.pkl2"), "rb"))
    col1, col2 = st.columns(2)

    with col1:

        campaign_map = {
        "Awareness": 0,
        "Conversion": 1,
        "Retention": 2,
        "Branding": 3,
        "Promotional": 4
}

        audience_map = {
        "Adults": 0,
        "Students": 1,
        "Professionals": 2,
        "Teenagers": 3,
        "Senior Citizens": 4
}

        segment_map = {
        "New Customers": 0,
        "Existing Customers": 1,
        "Premium Customers": 2,
        "VIP Customers": 3,
        "Loyal Customers": 4
}

        campaign_type_display = st.selectbox(
        "Campaign Type",
        list(campaign_map.keys()),
        key="rev_campaign"
)

        target_audience_display = st.selectbox(
        "Target Audience",
        list(audience_map.keys()),
        key="rev_target"
)

        customer_segment_display = st.selectbox(
        "Customer Segment",
        list(segment_map.keys()),
        key="rev_customer"
)

        campaign_type = campaign_map[campaign_type_display]
        target_audience = audience_map[target_audience_display]
        customer_segment = segment_map[customer_segment_display]

        duration = st.number_input(
            "Campaign Duration",
            min_value=1,
            value=30
        )

        engagement_score = st.slider(
            "Engagement Score",
            0,
            100,
            50
        )

    with col2:

        impressions = st.number_input(
            "Impressions",
            min_value=1,
            value=100000
        )

        clicks = st.number_input(
            "Clicks",
            min_value=0,
            value=5000
        )

        leads = st.number_input(
            "Leads",
            min_value=0,
            value=1000
        )

        conversions = st.number_input(
            "Conversions",
            min_value=0,
            value=500
        )

        acquisition_cost = st.number_input(
            "Acquisition Cost",
            min_value=0.0,
            value=50000.0
        )

    st.subheader("Marketing Channels")

    selected_channels = st.multiselect(
        "Select Channels",
        [
            "email",
            "facebook",
            "google",
            "instagram",
            "whatsapp",
            "youtube"
        ]
    )

    language = st.selectbox(
        "Language",
        [
            "Bengali",
            "English",
            "Hindi",
            "Tamil"
        ]
    )

    if st.button("Predict Profit/Loss"):

        ctr = (clicks / impressions) * 100 if impressions > 0 else 0

        conversion_rate = (conversions / clicks) * 100 if clicks > 0 else 0

        cost_per_click = acquisition_cost / clicks if clicks > 0 else 0

        input_data = {

    "campaign_type": campaign_type,

    "target_audience": target_audience,

    "duration": duration,

    "impressions": impressions,

    "clicks": clicks,

    "leads": leads,

    "conversions": conversions,

    "acquisition_cost": acquisition_cost,

    "engagement_score": engagement_score,

    "customer_segment": customer_segment,

    "ctr": ctr,

    "conversion_rate": conversion_rate,

    "cost_per_click": cost_per_click
}
        # One-Hot Encoding for Channels
        channels = [
            "email",
            "facebook",
            "google",
            "instagram",
            "whatsapp",
            "youtube"
        ]

        for ch in channels:
            input_data[f"channel_used_{ch}"] = 1 if ch in selected_channels else 0

        # One-Hot Encoding for Language
        languages = [
            "Bengali",
            "English",
            "Hindi",
            "Tamil"
        ]

        for lang in languages:
            input_data[f"language_{lang}"] = 1 if lang == language else 0

        input_df = pd.DataFrame([input_data])

        input_df = input_df.reindex(columns=profit_feature_columns, fill_value=0)

        prediction = model.predict(input_df)[0]

        probability = model.predict_proba(input_df)[0]

        st.divider()

        st.write("### Prediction")

        if prediction == 1:
            st.success("🟢 PROFIT")
        else:
            st.error("🔴 LOSS")

        st.metric(
            "Prediction",
            "PROFIT" if prediction == 1 else "LOSS"
        )

        st.write("### Prediction Probability")

        st.write(f"Profit : **{probability[1]*100:.2f}%**")

        st.write(f"Loss : **{probability[0]*100:.2f}%**")

        st.progress(float(max(probability)))
# ==========================================================
# MODEL INSIGHTS
# ==========================================================

elif page == "📊 Model Insights":

    import pandas as pd
    import plotly.express as px
    import streamlit as st

    st.title("📊 Model Insights")
    st.write("Performance summary of all trained Machine Learning models.")

    st.markdown("---")

    # ==========================================================
    # REGRESSION & CLASSIFICATION MODELS
    # ==========================================================

    col1, col2 = st.columns(2)

    # ==========================
    # Regression Models
    # ==========================

    with col1:

        st.subheader("📈 Regression Models")

        st.success("🏆 Best Model: Decision Tree Regressor")

        st.info("""
### Models Trained

✅ Linear Regression

⭐ Decision Tree Regressor (Best Model)
                
✅ Random Forest  Regressor

✅ Gradient Boosting Regressor

✅ XGBoost Regressor

-------------------------------------

Target Variable : Revenue

Saved Model : revenue_model.pkl
""")

        r1, r2 = st.columns(2)

        r1.metric("R² Score", "97.00%")
        r2.metric("RMSE", "₹41,744")

        r3, r4 = st.columns(2)

        r3.metric("MAE", "₹12,191")
        r4.metric("Features", len(revenue_feature_columns))

    # ==========================
    # Classification Models
    # ==========================

    with col2:

        st.subheader("📉 Classification Models")

        st.success("🏆 Best Model: XGBoost Classifier")

        st.info("""
### Models Trained

✅ Logistic Regression

✅ Decision Tree Classifier

✅ Random Forest Classifier
                
✅ Gradient Boosting Classifier

⭐ XGBoost Classifier (Best Model)

-------------------------------------

Target Variable : Profit / Loss

Saved Model : profit_loss_model.pkl
""")

        c1, c2 = st.columns(2)

        c1.metric("Accuracy", "95.01%")
        c2.metric("Precision", "95.42%")

        c3, c4 = st.columns(2)

        c3.metric("Recall", "94.83%")
        c4.metric("F1 Score", "95.12%")

    st.markdown("---")

    # ==========================================================
    # DATASET OVERVIEW
    # ==========================================================

    st.subheader("📂 Dataset Overview")

    total_campaigns = len(df)
    total_features = df.shape[1]

    profit_count = (df["profit_flag"] == 1).sum()
    loss_count = (df["profit_flag"] == 0).sum()

    missing_values = df.isnull().sum().sum()

    a, b, c, d, e = st.columns(5)

    a.metric("Campaigns", f"{total_campaigns:,}")
    b.metric("Features", total_features)
    c.metric("Profit", f"{profit_count:,}")
    d.metric("Loss", f"{loss_count:,}")
    e.metric("Missing", missing_values)

    st.markdown("---")

    # ==========================================================
    # REVENUE DISTRIBUTION & PROFIT/LOSS
    # ==========================================================

    col1, col2 = st.columns(2)

    with col1:

        st.subheader("📈 Revenue Distribution")

        fig = px.histogram(
            df,
            x="revenue",
            nbins=35,
            title="Revenue Distribution",
            color_discrete_sequence=["royalblue"]
        )

        fig.update_layout(
            xaxis_title="Revenue",
            yaxis_title="Frequency"
        )

        st.plotly_chart(fig, use_container_width=True)

    with col2:

        st.subheader("📊 Profit vs Loss")

        profit_df = pd.DataFrame({
            "Status": ["Profit", "Loss"],
            "Count": [profit_count, loss_count]
        })

        fig = px.bar(
            profit_df,
            x="Status",
            y="Count",
            color="Status",
            title="Profit vs Loss Campaigns",
            color_discrete_sequence=["green", "red"]
        )

        fig.update_layout(
            xaxis_title="Campaign Result",
            yaxis_title="Count"
        )

        st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")
        # ==========================================================
    # CAMPAIGN TYPE DISTRIBUTION
    # ==========================================================

    st.subheader("📢 Campaign Type Distribution")

    campaign_df = (
        df["campaign_type"]
        .value_counts()
        .reset_index()
    )

    campaign_df.columns = ["Campaign Type", "Count"]

    fig = px.bar(
        campaign_df,
        x="Campaign Type",
        y="Count",
        color="Count",
        color_continuous_scale="Blues",
        title="Campaign Type Distribution"
    )

    fig.update_layout(
        xaxis_title="Campaign Type",
        yaxis_title="Number of Campaigns"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")

    # ==========================================================
    # TOP 10 FEATURE IMPORTANCE
    # ==========================================================

    st.subheader("🎯 Top 10 Feature Importance")

    try:

        importance = revenue_model.feature_importances_

        feature_df = pd.DataFrame({
            "Feature": revenue_feature_columns,
            "Importance": importance
        })

        feature_df = (
            feature_df
            .sort_values(by="Importance", ascending=False)
            .head(10)
        )

        fig = px.bar(
            feature_df,
            x="Importance",
            y="Feature",
            orientation="h",
            color="Importance",
            color_continuous_scale="Viridis",
            title="Top 10 Important Features"
        )

        fig.update_layout(
            yaxis=dict(categoryorder="total ascending"),
            xaxis_title="Importance Score",
            yaxis_title="Features"
        )

        st.plotly_chart(fig, use_container_width=True)

    except AttributeError:
        st.warning(
            "Feature importance is not available for the selected regression model."
        )

    st.markdown("---")

    # ==========================================================
    # DATASET PREVIEW
    # ==========================================================

    st.subheader("📄 Dataset Preview")

    st.write("Preview of the first 10 records used for model training.")

    st.dataframe(
        df.head(10),
        use_container_width=True
    )

    st.markdown("---")

   