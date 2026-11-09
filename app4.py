import streamlit as st
import folium

from streamlit_folium import st_folium
from groq_client3 import analyze_image


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="GeoGuessr AI",
    page_icon="🌎",
    layout="wide"
)


# --------------------------------------------------
# CUSTOM STYLING
# --------------------------------------------------

st.markdown("""
<style>
    /* Main background */
    .stApp {
        background-color: #10151f;
        color: #f1f5f9;
    }

    /* Main content width */
    .block-container {
        padding-top: 2rem;
        padding-bottom: 3rem;
        max-width: 1250px;
    }

    /* Header */
    .main-title {
        font-size: 2.5rem;
        font-weight: 750;
        color: #f8fafc;
        margin-bottom: 0;
    }

    .subtitle {
        color: #94a3b8;
        font-size: 1rem;
        margin-top: 5px;
        margin-bottom: 30px;
    }

    /* Section headings */
    h2, h3 {
        color: #f1f5f9 !important;
    }

    /* Cards */
    div[data-testid="stVerticalBlockBorderWrapper"] {
        background-color: #192231;
        border: 1px solid #293548;
        border-radius: 12px;
        padding: 15px;
    }

    /* Metrics */
    div[data-testid="stMetric"] {
        background-color: #202c3d;
        border: 1px solid #334155;
        padding: 15px;
        border-radius: 10px;
    }

    div[data-testid="stMetricLabel"] {
        color: #94a3b8;
    }

    div[data-testid="stMetricValue"] {
        color: #f8fafc;
    }

    /* Buttons */
    .stButton > button {
        background-color: #2563eb;
        color: white;
        border: none;
        border-radius: 8px;
        font-weight: 600;
        height: 45px;
        transition: 0.2s;
    }

    .stButton > button:hover {
        background-color: #1d4ed8;
        color: white;
        border: none;
    }

    /* Upload area */
    [data-testid="stFileUploader"] {
        background-color: #192231;
        border: 1px dashed #475569;
        border-radius: 12px;
        padding: 15px;
    }

    /* Divider */
    hr {
        border-color: #293548;
    }

    /* Hide Streamlit branding */
    #MainMenu {
        visibility: hidden;
    }

    footer {
        visibility: hidden;
    }
</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# HEADER
# --------------------------------------------------

st.markdown(
    '<div class="main-title">🌎 GeoGuessr AI</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">AI-powered geographic location identification using computer vision.</div>',
    unsafe_allow_html=True
)


# --------------------------------------------------
# SCREENSHOT UPLOAD
# --------------------------------------------------

st.subheader("Analyze a Location")

uploaded_file = st.file_uploader(
    "Upload a GeoGuessr screenshot",
    type=["png", "jpg", "jpeg"],
    label_visibility="collapsed"
)

if uploaded_file:

    image_bytes = uploaded_file.getvalue()

    # Clear previous result when a different screenshot is uploaded
    if st.session_state.get("uploaded_name") != uploaded_file.name:
        st.session_state.pop("prediction", None)
        st.session_state["uploaded_name"] = uploaded_file.name

    if st.button("🌎 Analyze Screenshot", type="primary", use_container_width=True):

        with st.spinner("Analyzing geographic clues..."):

            try:
                data = analyze_image(image_bytes)
                st.session_state["prediction"] = data

            except Exception as e:
                st.session_state.pop("prediction", None)
                st.error(f"Analysis failed: {e}")


# --------------------------------------------------
# RESULTS
# --------------------------------------------------

if uploaded_file and "prediction" in st.session_state:

    data = st.session_state["prediction"]

    st.divider()

    st.subheader("Prediction Results")

    # Screenshot and prediction side by side
    image_col, result_col = st.columns([1, 1])

    with image_col:

        with st.container(border=True):

            st.markdown("### Uploaded Screenshot")

            st.image(
                image_bytes,
                use_container_width=True
            )

    with result_col:

        with st.container(border=True):

            st.markdown("### 🌎 Identified Location")

            st.markdown(
                f"<h2 style='color:#60a5fa;'>{data['country']}</h2>",
                unsafe_allow_html=True
            )

            st.write(data["location"])

            st.divider()

            metric_col1, metric_col2 = st.columns(2)

            with metric_col1:
                st.metric(
                    "Confidence",
                    data["confidence"]
                )

            with metric_col2:
                st.metric(
                    "Latitude",
                    f"{data['latitude']:.4f}°"
                )

            st.metric(
                "Longitude",
                f"{data['longitude']:.4f}°"
            )

            st.divider()

            st.markdown("**AI Reasoning**")

            st.write(data["reason"])

            if data.get("alternatives"):
                st.divider()
                st.markdown("**Alternative Countries Considered**")
                for a in data["alternatives"]:
                    if isinstance(a, dict):
                        st.markdown(
                            f"- **{a.get('country', '?')}**: "
                            f"{a.get('rejected_because', '')}"
                        )
                    else:
                        st.markdown(f"- {a}")            

    # --------------------------------------------------
    # MAP
    # --------------------------------------------------

    st.divider()

    st.subheader("📍 Predicted Location")

    latitude = data["latitude"]
    longitude = data["longitude"]

    st.caption(
        f"Estimated coordinates: {latitude:.6f}, {longitude:.6f}"
    )

    m = folium.Map(
        location=[latitude, longitude],
        zoom_start=12,
        tiles="OpenStreetMap"
    )

    folium.Marker(
        [latitude, longitude],
        popup=f"{data['country']} - {data['location']}",
        tooltip="AI Predicted Location",
        icon=folium.Icon(
            color="red",
            icon="info-sign"
        )
    ).add_to(m)

    st_folium(
        m,
        key="prediction_map",
        width=None,
        height=500,
        use_container_width=True,
        returned_objects=[]
    )


# --------------------------------------------------
# EMPTY STATE
# --------------------------------------------------

elif not uploaded_file:

    st.info("Upload a GeoGuessr screenshot above to get started.")

    st.markdown("""
    **How it works**

    1. Upload a GeoGuessr screenshot.
    2. Groq's vision model analyzes geographic clues.
    3. AI predicts the country and coordinates.
    4. View the prediction and its location on the map.
    """)
