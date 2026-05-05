# Smart Drone Construction Delay Report Generator
# Simple GUI app using Streamlit

# ======================
# INSTALL REQUIREMENTS
# ======================
# pip install streamlit opencv-python pillow numpy reportlab

# ======================
# RUN COMMAND
# ======================
# streamlit run app.py

import streamlit as st
import cv2
import numpy as np
from PIL import Image
from reportlab.platypus import SimpleDocTemplate, Paragraph
from reportlab.lib.styles import getSampleStyleSheet
import tempfile

st.title("🚀 Construction Delay Detection via Drone Images")

st.write("Upload two drone images (Before and After) to detect construction progress and generate report.")

# Upload images
img1_file = st.file_uploader("Upload BEFORE image", type=["jpg","png"])
img2_file = st.file_uploader("Upload AFTER image", type=["jpg","png"])


def process_images(img1, img2):
    # Convert to grayscale
    gray1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
    gray2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)

    # Resize to same size
    gray2 = cv2.resize(gray2, (gray1.shape[1], gray1.shape[0]))

    # Compute difference
    diff = cv2.absdiff(gray1, gray2)

    # Threshold
    _, thresh = cv2.threshold(diff, 30, 255, cv2.THRESH_BINARY)

    # Calculate change percentage
    change_pixels = np.sum(thresh > 0)
    total_pixels = thresh.size
    change_percent = (change_pixels / total_pixels) * 100

    return thresh, change_percent


def generate_report(change_percent):
    if change_percent < 5:
        status = "⚠️ HIGH DELAY (Very little progress)"
    elif change_percent < 20:
        status = "⚠️ MODERATE DELAY"
    else:
        status = "✅ GOOD PROGRESS"

    report_text = f"""
    Construction Progress Report
    ---------------------------
    Change Detected: {change_percent:.2f}%
    Status: {status}
    """
    return report_text


def create_pdf(report_text):
    temp_file = tempfile.NamedTemporaryFile(delete=False, suffix=".pdf")
    doc = SimpleDocTemplate(temp_file.name)
    styles = getSampleStyleSheet()
    story = []
    story.append(Paragraph(report_text, styles["Normal"]))
    doc.build(story)
    return temp_file.name


if img1_file and img2_file:
    # Read images
    img1 = np.array(Image.open(img1_file))
    img2 = np.array(Image.open(img2_file))

    st.subheader("Uploaded Images")
    st.image([img1, img2], caption=["Before", "After"], width=300)

    # Process
    diff_img, change_percent = process_images(img1, img2)

    st.subheader("Detected Changes")
    st.image(diff_img, caption="White = Change Area")

    st.subheader("📊 Analysis")
    st.write(f"Change Percentage: {change_percent:.2f}%")

    report = generate_report(change_percent)
    st.text(report)

    # Generate PDF
    pdf_path = create_pdf(report)

    with open(pdf_path, "rb") as f:
        st.download_button("📥 Download Report PDF", f, file_name="construction_report.pdf")

else:
    st.info("Please upload both images to proceed.")
