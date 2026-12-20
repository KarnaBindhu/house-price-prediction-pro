import streamlit as st
import pandas as pd
import joblib
import base64
from pathlib import Path

# Page configuration
st.set_page_config(
    page_title="Hyderabad House Prediction",
    page_icon="🏡",
    layout="wide"
)

# Load trained ML model
@st.cache_resource
def load_model():
    model_path = Path(__file__).parent / "models" / "house_price_model.pkl"
    return joblib.load(model_path)

model = load_model()

# House image
house_image = "https://images.unsplash.com/photo-1600585154340-be6161a56a0c?w=1000&q=90"

# Load Hyderabad city background
background_path = Path(__file__).parent / "assets" / "hyderabad_city.jpg"
background_base64 = base64.b64encode(background_path.read_bytes()).decode()

# Custom UI styling
st.markdown("""
<style>
.stApp {
    background-image:
        linear-gradient(rgba(255,255,255,0.40), rgba(255,255,255,0.40)),
        url("data:image/jpeg;base64,__BACKGROUND_BASE64__") !important;
    background-size: cover !important;
    background-position: center center !important;
    background-attachment: fixed !important;
    background-repeat: no-repeat !important;
}

/* Glass-style prediction panel */
.stApp [data-testid="stHorizontalBlock"] > [data-testid="column"]:nth-child(2) {
    background: rgba(250, 252, 248, 0.97) !important;
    padding: 28px !important;
    border-radius: 24px !important;
    border: 1px solid rgba(255, 255, 255, 0.95) !important;
    box-shadow: 0 16px 40px rgba(15, 40, 32, 0.20) !important;
    min-height: 500px;
}

/* Clear input values */
.stApp input,
.stApp div[data-baseweb="select"] > div {
    background-color: #ffffff !important;
    color: #102b3f !important;
    font-size: 16px !important;
    border-radius: 9px !important;
}

.stApp input::placeholder {
    color: #64748b !important;
}

.stApp [data-testid="stWidgetLabel"] p {
    color: #102b3f !important;
    font-size: 15px !important;
    font-weight: 750 !important;
}

/* Premium property input styling */

/* Input fields */
.stApp input,
.stApp div[data-baseweb="select"] > div {
    background-color: #ffffff !important;
    color: #183b35 !important;
    border-radius: 9px !important;
}

/* Input borders */
.stApp input,
.stApp div[data-baseweb="select"] > div {
    border-color: #cbd8cc !important;
}

/* Input text */
.stApp input,
.stApp input::placeholder {
    color: #183b35 !important;
}

/* Prediction button */
.stButton > button {
    background: #183b35 !important;
    color: #ffffff !important;
    border: 1px solid #183b35 !important;
    border-radius: 10px !important;
    min-height: 50px !important;
    font-size: 16px !important;
    font-weight: 700 !important;
    transition: all 0.2s ease;
}

.stButton > button:hover {
    background: #c49a55 !important;
    border-color: #c49a55 !important;
    color: #183b35 !important;
}

/* Form labels */
[data-testid="stWidgetLabel"] p {
    color: #183b35 !important;
    font-weight: 700 !important;
}

/* Visible section headings */
.stApp [data-testid="stSubheader"] {
    color: #183b35 !important;
    background-color: #e8eee5 !important;
    padding: 12px 16px !important;
    border-left: 5px solid #c49a55 !important;
    border-radius: 8px !important;
    font-size: 25px !important;
    font-weight: 800 !important;
    display: block !important;
    opacity: 1 !important;
}

.block-container {
    max-width: 1200px;
    padding-top: 1.5rem;
}

.stMarkdown, .stMarkdown p, label,
[data-testid="stWidgetLabel"] p {
    color: #183b35 !important;
}

.hero-title {
    text-align: center;
    font-size: 34px;
    font-weight: 800;
    color: #183b35;
    padding: 25px 0 20px 0;
}

.hero-title span {
    color: #c49a55;
}

.house-heading {
    color: #183b35;
    font-size: 32px;
    font-weight: 850;
    letter-spacing: -0.8px;
    margin: 0 0 20px 2px;
}

.stImage img {
    border-radius: 18px;
    box-shadow: 0 12px 30px rgba(24, 59, 53, 0.16);
}

.house-card {
    background: linear-gradient(145deg, #ffffff, #f5f3e9);
    border-radius: 24px;
    padding: 16px;
    border: 1px solid #e3e5dc;
    box-shadow: 0 10px 30px rgba(24, 59, 53, 0.09);
}

.house-label {
    color: #183b35;
    font-size: 19px;
    font-weight: 700;
    text-align: center;
    margin-top: 12px;
}

.house-caption {
    color: #72796f;
    font-size: 13px;
    text-align: center;
    margin-top: 5px;
}

.result-card {
    background: linear-gradient(135deg, #183b35, #24594c);
    padding: 32px 24px;
    border-radius: 20px;
    color: #ffffff;
    text-align: center;
    margin-top: 22px;
    border: 1px solid #c49a55;
    box-shadow: 0 8px 24px rgba(24, 59, 53, 0.15);
}

.result-label {
    font-size: 17px;
    font-weight: 600;
    color: #e5eee8;
    margin-bottom: 12px;
}

.result-price {
    font-size: 44px;
    font-weight: 850;
    color: #f0cf91;
    margin: 10px 0;
    letter-spacing: 1px;
}

.result-card p {
    color: #d5e1d9 !important;
    font-size: 13px;
    margin-top: 12px;
}

div.stButton > button {
    background: #183b35;
    color: white;
    border-radius: 10px;
    border: none;
    min-height: 48px;
    font-weight: 700;
}

div.stButton > button:hover {
    background: #c49a55;
    color: white;
}

footer {
    visibility: hidden;
}
</style>
""".replace("__BACKGROUND_BASE64__", background_base64), unsafe_allow_html=True)

# Centered header
st.markdown(
    '<div class="hero-title">🏡 Hyderabad <span>House Prediction</span></div>',
    unsafe_allow_html=True
)

st.divider()

# Main layout
left, right = st.columns([1.15, 0.85], gap="large")

# LEFT SIDE - Elegant house showcase
with left:
    st.markdown(
        '<div style="color:#b18a48; font-size:12px; '
        'font-weight:800; letter-spacing:2px; margin-bottom:12px;">'
        'HYDERABAD · PREMIUM PROPERTIES</div>'
        '<div class="house-heading">'
        'Find a Home That Feels Like Yours.'
        '</div>',
        unsafe_allow_html=True
    )

    
    st.image(
        str(Path(__file__).parent / "assets" / "house.jpg"),
        use_container_width=True,
        output_format="JPEG"
    )

    st.markdown(
        '<div class="house-caption">'
        'Explore property estimates across Hyderabad'
        '</div>',
        unsafe_allow_html=True
    )

    
# RIGHT SIDE - Prediction form and result
with right:
    st.markdown(
        '<h2 style="color:#183b35 !important; background:#e8eee5; '
        'padding:12px 16px; border-left:5px solid #c49a55; '
        'border-radius:8px; font-size:25px;">Property Details</h2>',
        unsafe_allow_html=True
    )

    area = st.number_input(
        "Property Area",
        min_value=100,
        max_value=45000,
        value=1800,
        step=50
    )

    bhk = st.selectbox(
        "Number of BHK",
        [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
        index=2
    )

    property_type = st.selectbox(
        "Property Type",
        [
            "Apartment",
            "Villa",
            "Independent House",
            "Independent Floor",
            "Residential Plot",
            "Studio Apartment"
        ]
    )

    location = st.text_input(
        "Location",
        value="kokapet",
        placeholder="Example: Kokapet, Ameenpur, Kondapur"
    )

    predict_button = st.button(
        "🔍 Predict Property Price",
        use_container_width=True
    )

    st.markdown(
        '<h2 style="color:#183b35 !important; background:#e8eee5; '
        'padding:12px 16px; border-left:5px solid #c49a55; '
        'border-radius:8px; font-size:25px;">Prediction Result</h2>',
        unsafe_allow_html=True
    )

    if predict_button:
        if not location.strip():
            st.error("Please enter a property location.")

        else:
            input_data = pd.DataFrame([{
                "area": area,
                "bhk": None if property_type == "Residential Plot" else bhk,
                "property_type": property_type,
                "location_clean": location.strip().lower()
            }])

            prediction = model.predict(input_data)[0]

            st.markdown(
                f"""
                <div class="result-card">
                    <div class="result-label">Estimated Property Price</div>
                    <div class="result-price">{prediction:,.2f}</div>
                    <p style="color:#d5e1d9;">Dataset price units</p>
                </div>
                """,
                unsafe_allow_html=True
            )

            st.markdown(
                f"""
                <div style="
                    background:#ffffff;
                    padding:20px;
                    border-radius:16px;
                    border:1px solid #dce5dc;
                    margin-top:18px;
                ">
                    <h3 style="color:#183b35; margin-top:0;">
                        Property Summary
                    </h3>
                    <p style="color:#183b35;">
                        📍 <b>Location:</b> {location.strip().title()}
                    </p>
                    <p style="color:#183b35;">
                        🏠 <b>Property:</b> {property_type}
                    </p>
                    <p style="color:#183b35;">
                        📐 <b>Area:</b> {area:,} sq. ft.
                    </p>
                    <p style="color:#183b35;">
                        🛏️ <b>BHK:</b> {"Not applicable" if property_type == "Residential Plot" else bhk}
                    </p>
                </div>
                """,
                unsafe_allow_html=True
            )

            st.success("Prediction generated successfully!")

            st.caption(
                "This is an experimental machine learning estimate, "
                "not a professional property valuation."
            )

    else:
        st.info("Enter property details and click Predict Property Price.")

st.divider()

st.markdown(
    """
    <div style="
        background: rgba(250,252,248,0.97);
        padding: 22px;
        margin-top: 25px;
        border-radius: 16px;
        border: 1px solid #dce5dc;
        box-shadow: 0 6px 20px rgba(15,40,32,0.12);
        text-align: center;
    ">
        <div style="
            color: #183b35;
            font-size: 16px;
            font-weight: 800;
            margin-bottom: 7px;
        ">
            HomePrice | Hyderabad House Price Prediction
        </div>
        <div style="
            color: #52665c;
            font-size: 13px;
        ">
            Built with Python, Scikit-learn and Streamlit
        </div>
    </div>
    """,
    unsafe_allow_html=True
)
