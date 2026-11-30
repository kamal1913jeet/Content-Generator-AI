import json
import streamlit as st
from ai_engine import (
    ASPECT_RATIOS,
    add_poster_banner,
    generate_animation_from_image,
    generate_creative_brief,
    generate_image_from_prompt,
    refine_with_gemini,
)
st.set_page_config(page_title="Web-to-GenAI Content Studio", layout="wide")

if "scraped_data" not in st.session_state:
    st.session_state.scraped_data = None
if "creative_brief" not in st.session_state:
    st.session_state.creative_brief = None
if "generated_image" not in st.session_state:
    st.session_state.generated_image = None
if "generated_video" not in st.session_state:
    st.session_state.generated_video = None

# --- SIDEBAR ---
st.sidebar.header("1. JSON Knowledge Base (Optional)")
uploaded_file = st.sidebar.file_uploader(
    "Upload scraped JSON file",
    type=["json"],
    help="Upload your website JSON to automatically inject brand, courses, locations, and highlights.",
)

if uploaded_file is not None:
    try:
        st.session_state.scraped_data = json.load(uploaded_file)
    except Exception as exc:
        st.sidebar.error(f"Invalid JSON file: {exc}")

if st.session_state.scraped_data is not None:
    if st.sidebar.button("Clear JSON (Switch to Prompt-Only)"):
        st.session_state.scraped_data = None
        st.rerun()

st.sidebar.divider()
st.sidebar.header("2. Optional Gemini Refinement")
gemini_api_key = st.sidebar.text_input("Gemini API Key (optional)", type="password")
use_gemini = st.sidebar.checkbox("Refine prompts with Gemini", value=False)

# --- MAIN PAGE ---
st.title("Web-to-GenAI Content Studio")
st.caption("Generate brand-grounded visuals and MP4 motion clips from a JSON file or a direct prompt.")

aspect_choice = st.selectbox("Aspect Ratio", list(ASPECT_RATIOS.keys()), index=0)
width, height = ASPECT_RATIOS[aspect_choice]

col_txt1, col_txt2 = st.columns(2)
with col_txt1:
    poster_headline = st.text_input("Overlay Headline (optional)", placeholder="e.g., 6-Month Industrial Training")
with col_txt2:
    poster_sub = st.text_input("Overlay Subline (optional)", placeholder="e.g., Data Science & AI • Patiala")

if st.button("Generate Image from Prompt"):
    try:
        with st.spinner("Generating image..."):
            raw_img = generate_image_from_prompt(
                brief["image_prompt"],
                width=width,
                height=height,
            )
            st.session_state.generated_image = add_poster_banner(
                raw_img,
                headline=poster_headline,
                subheadline=poster_sub,
            )
            st.session_state.generated_video = None
    except Exception as exc:
        st.error(f"Image generation failed: {exc}")

if st.session_state.generated_image:
    st.image(
        st.session_state.generated_image,
        caption="Generated Visual",
        width="stretch",
    )
    st.download_button(
        label="Download Image (PNG)",
        data=st.session_state.generated_image,
        file_name="generated_visual.png",
        mime="image/png",
    )

    col_m1, col_m2 = st.columns(2)
    with col_m1:
        motion_style = st.selectbox(
            "Motion Preset",
            ["zoom_in", "zoom_out", "pan_right", "pan_left"],
        )
    with col_m2:
        duration_sec = st.slider("Clip Duration (sec)", min_value=2.0, max_value=8.0, value=4.0, step=0.5)

    if st.button("Animate Image (MP4)"):
        try:
            with st.spinner("Rendering smooth motion clip..."):
                st.session_state.generated_video = generate_animation_from_image(
                    st.session_state.generated_image,
                    duration_sec=duration_sec,
                    motion_style=motion_style,
                )
        except Exception as exc:
            st.error(f"Animation failed: {exc}")

    if st.session_state.generated_video:
        st.video(st.session_state.generated_video)
        st.download_button(
            label="Download Animation (MP4)",
            data=st.session_state.generated_video,
            file_name="promotional_clip.mp4",
            mime="video/mp4",
        )
