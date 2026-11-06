import streamlit as st
import folium

from streamlit_folium import st_folium
from groq_client2 import analyze_image

st.set_page_config(
    page_title="GeoGuessr AI",
    page_icon="🌎",
    layout="wide"
)

st.title("🌎 GeoGuessr AI")
st.write("Upload a GeoGuessr screenshot to identify its location.")

uploaded_file = st.file_uploader(
    "Upload GeoGuessr screenshot",
    type=["png", "jpg", "jpeg"]
)

if uploaded_file:

    image_bytes = uploaded_file.getvalue()

    st.image(
        image_bytes,
        caption="Uploaded GeoGuessr screenshot",
        use_container_width=True
    )

    if st.button("Analyze Screenshot", type="primary"):

        with st.spinner("AI identifying location..."):

            try:
                data = analyze_image(image_bytes)

                st.session_state["prediction"] = data

            except Exception as e:
                st.session_state.pop("prediction", None)
                st.error(f"Analysis failed: {e}")


# Display results
if "prediction" in st.session_state:

    data = st.session_state["prediction"]

    st.divider()

    st.subheader("AI Prediction")

    st.success(f"🌎 Country: {data['country']}")

    col1, col2 = st.columns(2)

    with col1:
        st.metric("Location", data["location"])

    with col2:
        st.metric("Confidence", data["confidence"])

    st.write("**Reasoning:**")
    st.write(data["reason"])

    st.divider()

    st.subheader("📍 Predicted Location")

    latitude = data["latitude"]
    longitude = data["longitude"]

    st.write(f"Latitude: {latitude:.6f}")
    st.write(f"Longitude: {longitude:.6f}")

    # Create interactive map
    m = folium.Map(
        location=[latitude, longitude],
        zoom_start=12,
        tiles="OpenStreetMap"
    )

    folium.Marker(
        [latitude, longitude],
        popup=f"{data['country']} - {data['location']}",
        tooltip="AI Predicted Location",
        icon=folium.Icon(color="red", icon="info-sign")
    ).add_to(m)

    # Display map
    st_folium(
    m,
    key="prediction_map",
    width=None,
    height=500,
    use_container_width=True,
    returned_objects=[]
)