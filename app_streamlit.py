import streamlit as st
import os
import numpy as np
import cv2
from skimage.metrics import structural_similarity as ssim_func

# Import your QNN functions
from qnn_watermark import (
    train_from_image_folder,
    load_models,
    save_models,
    embed_image_with_qnn,
    reconstruct_image_with_qnn,
    read_gray,
    save_gray,
    psnr,
    msme,
    uiqi,
)

st.set_page_config(page_title="QNN Watermarking (PennyLane)", layout="wide")
st.title("QNN Watermarking — PennyLane Hybrid")

# Sidebar panels for model actions
st.sidebar.header("Model / Training")

model_file = st.sidebar.text_input("Model filename", value="qnn_models.npz")
train_folder = st.sidebar.text_input("Training images folder", value="trained_images")
train_epochs = st.sidebar.slider("Training epochs", min_value=5, max_value=200, value=20, step=5)
samples_per_image = st.sidebar.slider("Samples per image", min_value=50, max_value=1000, value=300, step=50)
block_size = st.sidebar.selectbox("Block size (LL blocks)", [4, 8, 16], index=1)
alpha_scale = st.sidebar.slider("Embedding amplitude scale", 0.01, 0.2, 0.05, step=0.01)

col_train, col_load = st.sidebar.columns(2)
train_click = col_train.button("Train model")
load_click = col_load.button("Load model")

# Model state
if "enc" not in st.session_state:
    st.session_state.enc = None
    st.session_state.dec = None
    st.session_state.model_loaded = False

# Training
if train_click:
    if not os.path.isdir(train_folder):
        st.sidebar.error(f"Training folder '{train_folder}' not found. Create it and add images (.png/.jpg).")
    else:
        with st.spinner("Training model (this may take a while)..."):
            try:
                enc, dec = train_from_image_folder(
                    train_folder,
                    model_out=model_file,
                    block_size=block_size,
                    samples_per_image=samples_per_image,
                    epochs=train_epochs,
                )
                st.session_state.enc = enc
                st.session_state.dec = dec
                st.session_state.model_loaded = True
                st.success(f"Training finished. Model saved to '{model_file}'.")
            except Exception as e:
                st.error(f"Training failed: {e}")

# Loading
if load_click:
    if not os.path.exists(model_file):
        st.sidebar.error(f"Model file '{model_file}' not found in project folder.")
    else:
        try:
            enc, dec = load_models(model_file)
            st.session_state.enc = enc
            st.session_state.dec = dec
            st.session_state.model_loaded = True
            st.sidebar.success(f"Model '{model_file}' loaded.")
        except Exception as e:
            st.sidebar.error(f"Failed to load model: {e}")

# Main UI mode
mode = st.radio("Select mode", ["Embed", "Reconstruct (Extract)"], index=0)

# File uploaders
if mode == "Embed":
    st.subheader("Embed watermark into a cover image")
    cover_file = st.file_uploader("Upload Cover Image (to hide watermark)", type=["png", "jpg", "jpeg"], key="cover_embed")
    watermark_file = st.file_uploader("Upload Watermark Image (logo/pattern)", type=["png", "jpg", "jpeg"], key="wm_embed")
else:
    st.subheader("Reconstruct original (requires watermarked image and the same watermark used)")
    watermarked_file = st.file_uploader("Upload Watermarked Image", type=["png", "jpg", "jpeg"], key="cover_recon")
    watermark_file = st.file_uploader("Upload Watermark Image (same used during embed)", type=["png", "jpg", "jpeg"], key="wm_recon")

# Helper to save uploaded files
def save_upload_to_temp(uploaded_file, prefix="tmp"):
    os.makedirs("uploads", exist_ok=True)
    path = os.path.join("uploads", f"{prefix}_{uploaded_file.name}")
    with open(path, "wb") as f:
        f.write(uploaded_file.getbuffer())
    return path

# Run button
run_button = st.button("Run QNN Watermarking")

if run_button:
    if not st.session_state.model_loaded:
        st.error("Please train or load a model first (sidebar).")
    else:
        try:
            enc = st.session_state.enc
            dec = st.session_state.dec

            if mode == "Embed":
                if cover_file is None or watermark_file is None:
                    st.error("Please upload both cover and watermark images.")
                else:
                    cover_path = save_upload_to_temp(cover_file, "cover")
                    wm_path = save_upload_to_temp(watermark_file, "wm")
                    cover = read_gray(cover_path)
                    wm = read_gray(wm_path)

                    # resize watermark to cover if needed
                    if wm.shape != cover.shape:
                        wm = cv2.resize(wm, (cover.shape[1], cover.shape[0]), interpolation=cv2.INTER_AREA)

                    with st.spinner("Embedding with QNN encoder..."):
                        watermarked = embed_image_with_qnn(cover, wm, enc, block_size=block_size, alpha_scale=alpha_scale)
                        out_path = "output_watermarked.png"
                        save_gray(out_path, watermarked)

                    st.image(out_path, caption="Watermarked Image", use_container_width=True)
                    st.success("Watermarked image generated.")
                    st.download_button("Download watermarked image", data=open(out_path, "rb").read(), file_name=out_path, mime="image/png")

                    # ✅ METRICS FIXED
                    st.write("### Metrics (cover vs watermarked):")
                    st.write(f"PSNR: {psnr(cover, watermarked):.2f} dB")
                    st.write(f"SSIM: {ssim_func(cover, watermarked, data_range=255):.4f}")
                    st.write(f"MSME: {msme(cover, watermarked):.6f}")
                    st.write(f"UIQI: {uiqi(cover, watermarked):.4f}")

            else:  # Reconstruct
                if watermarked_file is None or watermark_file is None:
                    st.error("Please upload both the watermarked image and the watermark image used during embedding.")
                else:
                    wm_path = save_upload_to_temp(watermark_file, "wm")
                    watermarked_path = save_upload_to_temp(watermarked_file, "watermarked")
                    watermarked = read_gray(watermarked_path)
                    wm = read_gray(wm_path)

                    if wm.shape != watermarked.shape:
                        wm = cv2.resize(wm, (watermarked.shape[1], watermarked.shape[0]), interpolation=cv2.INTER_AREA)

                    with st.spinner("Reconstructing original using QNN decoder..."):
                        reconstructed = reconstruct_image_with_qnn(watermarked, wm, dec, block_size=block_size, alpha_scale=alpha_scale)
                        out_path = "output_reconstructed.png"
                        save_gray(out_path, reconstructed)

                    st.image(out_path, caption="Reconstructed Image", use_container_width=True)
                    st.success("Reconstruction finished.")
                    st.download_button("Download reconstructed image", data=open(out_path, "rb").read(), file_name=out_path, mime="image/png")

                    st.write("### Metrics (watermarked vs reconstructed):")
                    st.write(f"PSNR: {psnr(watermarked, reconstructed):.2f} dB")
                    st.write(f"SSIM: {ssim_func(watermarked, reconstructed, data_range=255):.4f}")
                    st.write(f"MSME: {msme(watermarked, reconstructed):.6f}")
                    st.write(f"UIQI: {uiqi(watermarked, reconstructed):.4f}")

        except Exception as e:
            st.error(f"Processing failed: {e}")
