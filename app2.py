import streamlit as st
from groq_client import analyze_image

st.set_page_config(
    page_title="GeoGuessr AI",
    page_icon="🌎",
    layout="wide"
)

st.title("🌎 GeoGuessr AI")
st.write("Upload a GeoGuessr screenshot to identify the country.")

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
        with st.spinner("AI identifying country..."):
            try:
                data = analyze_image(image_bytes)

                st.session_state["country"] = data["country"]

            except Exception as e:
                st.session_state.pop("country", None)
                st.error(f"Analysis failed: {e}")

if "country" in st.session_state:
    data = {"country": st.session_state["country"]}
    st.subheader("AI Prediction")
    # st.success(f"🌎 Country: {st.session_state['country']}")
    st.success(f"🌎 Country: {data['country'].replace('COUNTRY:', '').strip()}")