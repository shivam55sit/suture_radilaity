# app.py
import streamlit as st
import os
from pathlib import Path
from PIL import Image
import shutil
import traceback

# Import functions from your scripts (must be in same folder or in PYTHONPATH)
from single_mask_generate import process_single_image
from fixed_mask import fix_and_count_sutures

st.set_page_config(page_title="Suture Detection App", layout="wide")
st.title("🔍 Keratoplasty Suture Detection & Angle Measurement")

# Directories
BASE_DIR = Path.cwd()
UPLOAD_DIR = BASE_DIR / "uploaded_image"
OUTPUT_DIR = BASE_DIR / "single_output"
FIXED_DIR = BASE_DIR / "fixed_output"

for d in (UPLOAD_DIR, OUTPUT_DIR, FIXED_DIR):
    d.mkdir(parents=True, exist_ok=True)

# helper: clear session keys used
def clear_mask_session():
    for k in ("base_name", "suture_mask_path", "limbus_mask_path", "combined_mask_path", "contour_overlay_path"):
        if k in st.session_state:
            del st.session_state[k]

# Upload
uploaded_file = st.file_uploader("Upload Slit-Lamp Image", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # Save uploaded file
    input_image_path = UPLOAD_DIR / uploaded_file.name
    with open(input_image_path, "wb") as f:
        f.write(uploaded_file.getbuffer())

    st.success("Image uploaded.")
    st.image(Image.open(input_image_path), caption="Original Input Image", use_column_width=True)

    # Reset any previous mask selections when a new file is uploaded
    if st.button("Generate Suture & Limbus Masks"):
        try:
            with st.spinner("Generating masks... this may take a moment"):
                # call the function from single_mask_generate (it saves files to OUTPUT_DIR)
                process_single_image(str(input_image_path), output_dir=str(OUTPUT_DIR))

                base_name = input_image_path.stem
                # Build expected filenames (same conventions as your script)
                suture_mask = OUTPUT_DIR / f"{base_name}_suture_mask.png"
                limbus_mask = OUTPUT_DIR / f"{base_name}_limbus_mask.png"
                combined_mask = OUTPUT_DIR / f"{base_name}_combined_mask.png"
                contour_overlay = OUTPUT_DIR / f"{base_name}_combined_contour.png"

                # Verify existence and store in session_state
                if not suture_mask.exists():
                    st.error(f"Suture mask not found at {suture_mask}")
                else:
                    st.session_state["base_name"] = base_name
                    st.session_state["suture_mask_path"] = str(suture_mask)
                    st.session_state["limbus_mask_path"] = str(limbus_mask) if limbus_mask.exists() else ""
                    st.session_state["combined_mask_path"] = str(combined_mask) if combined_mask.exists() else ""
                    st.session_state["contour_overlay_path"] = str(contour_overlay) if contour_overlay.exists() else ""

            st.success("Mask generation finished.")
        except Exception as e:
            st.error("Error while generating masks.")
            st.text(traceback.format_exc())

# If masks are in session_state, show them and allow selection
if "suture_mask_path" in st.session_state:
    st.subheader("Generated Masks")
    base = st.session_state.get("base_name", "output")

    # Show masks in two columns
    col1, col2 = st.columns(2)
    with col1:
        if st.session_state.get("suture_mask_path"):
            st.image(st.session_state["suture_mask_path"], caption="Suture Mask", use_column_width=True)
        if st.session_state.get("limbus_mask_path"):
            st.image(st.session_state["limbus_mask_path"], caption="Limbus Mask", use_column_width=True)

    with col2:
        if st.session_state.get("combined_mask_path"):
            st.image(st.session_state["combined_mask_path"], caption="Combined Mask", use_column_width=True)
        if st.session_state.get("contour_overlay_path"):
            st.image(st.session_state["contour_overlay_path"], caption="Contour Overlay", use_column_width=True)

    st.markdown("---")
    st.info("Select which suture mask to use, then click **Count Sutures & Calculate Angles**.")

    # If multiple candidate suture masks (e.g., if user previously generated several), let user choose.
    # We'll search the OUTPUT_DIR for files matching base_name + '*suture*'
    candidate_masks = sorted([str(p) for p in OUTPUT_DIR.glob(f"{base}*suture*")])
    if not candidate_masks:
        # fallback to stored path
        candidate_masks = [st.session_state["suture_mask_path"]]

    # Display radio for selection
    selected_mask = st.radio("Choose suture mask to use for counting:", candidate_masks, index=0)

    # Button to run counting
    if st.button("Count Sutures & Calculate Angles"):
        try:
            with st.spinner("Fixing mask, skeletonizing and calculating angles..."):
                # create unique output names under FIXED_DIR
                fixed_mask_out = FIXED_DIR / f"{base}_fixed_suture_mask.png"
                angle_vis_out = FIXED_DIR / f"{base}_suture_angles_visual.png"

                suture_count, angles = fix_and_count_sutures(
                    mask_path=selected_mask,
                    output_mask_path=str(fixed_mask_out),
                    output_vis_path=str(angle_vis_out)
                )

            st.success("Suture counting complete.")
            st.subheader("📌 Results")
            st.markdown(f"**Total Sutures Detected:** {suture_count}")
            st.markdown(f"**Angles (degrees):** {', '.join([str(round(a,1)) for a in angles]) if angles else '[]'}")

            # Display outputs side-by-side
            c1, c2 = st.columns(2)
            with c1:
                if fixed_mask_out.exists():
                    st.image(str(fixed_mask_out), caption="Cleaned Suture Mask", use_column_width=True)
            with c2:
                if angle_vis_out.exists():
                    st.image(str(angle_vis_out), caption="Angle Visualization", use_column_width=True)

        except Exception as e:
            st.error("Error during suture count / angle computation.")
            st.text(traceback.format_exc())

# If no upload yet, show instructions
if uploaded_file is None:
    st.info(
        "Upload a slit-lamp image, click **Generate Suture & Limbus Masks**. "
        "After masks are generated, choose the suture mask and click **Count Sutures & Calculate Angles**."
    )

# Button to clear session and files (optional)
if st.button("Clear generated outputs and session"):
    try:
        clear_mask_session()
        # remove files in OUTPUT_DIR and FIXED_DIR
        for d in (OUTPUT_DIR, FIXED_DIR):
            for p in d.iterdir():
                try:
                    p.unlink()
                except Exception:
                    pass
        st.success("Cleared outputs and session state.")
    except Exception as e:
        st.error("Failed to clear outputs.")
        st.text(traceback.format_exc())
