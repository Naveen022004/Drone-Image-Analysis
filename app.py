import streamlit as st
import cv2
import numpy as np
from PIL import Image
from image_geometry import resize_images
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle
)
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.pagesizes import A4
from io import BytesIO


# ============================================================
# STREAMLIT CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Smart Drone Construction Delay Detector",
    page_icon="🚧",
    layout="wide"
)


# ============================================================
# CUSTOM CSS
# ============================================================

st.markdown(
    """
    <style>
        @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&display=swap');
        html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
        .stApp { background: #f5f7fb; }
        [data-testid="stSidebar"] { background: #14213d; }
        [data-testid="stSidebar"] * { color: #f4f7ff !important; }
        [data-testid="stMetric"] { background: #fff; border: 1px solid #e6eaf1; border-radius: 13px; padding: 15px 16px; box-shadow: 0 2px 8px rgba(20,33,61,.04); }
        [data-testid="stMetricLabel"] { color: #667085; }
        [data-testid="stMetricValue"] { color: #14213d; }
        div[data-testid="stVerticalBlockBorderWrapper"] { background: #fff; border-color: #e6eaf1; border-radius: 13px; }
        .hero-kicker { color: #5272b8; font-size: .78rem; font-weight: 700; letter-spacing: .12em; text-transform: uppercase; }
        .hero-subtitle { color: #667085; font-size: 1rem; margin-top: -8px; margin-bottom: 22px; }
        .status-box { padding: 18px; border-radius: 12px; text-align: center; font-size: 1.2rem; font-weight: 700; margin: 12px 0; background: #eef3ff; color: #23427d; border: 1px solid #dce6fb; }
        div.stButton > button, div.stDownloadButton > button { border-radius: 9px; font-weight: 600; }
    </style>
    """,
    unsafe_allow_html=True
)


# ============================================================
# HEADER
# ============================================================

st.markdown('<div class="hero-kicker">Computer vision · Construction monitoring</div>', unsafe_allow_html=True)
st.title("Drone Image Analysis")
st.markdown(
    '<div class="hero-subtitle">Compare two site images, highlight visual changes and create a shareable progress report.</div>',
    unsafe_allow_html=True
)


# ============================================================
# SIDEBAR
# ============================================================

st.sidebar.markdown("## 🚁 Site analysis")
st.sidebar.caption("Configure the visual change detector")

diff_threshold = st.sidebar.slider(
    "Change Sensitivity",
    min_value=10,
    max_value=80,
    value=30,
    step=5
)

min_area = st.sidebar.slider(
    "Minimum Change Area",
    min_value=20,
    max_value=2000,
    value=150,
    step=10
)

with st.sidebar.expander("How settings work"):
    st.write("**Change sensitivity:** lower values detect subtler pixel differences.")
    st.write("**Minimum change area:** filters out small regions that may be image noise.")
st.sidebar.warning("Use images captured from similar viewpoints and lighting for more reliable comparisons.")


# ============================================================
# FILE UPLOADERS
# ============================================================

col1, col2 = st.columns(2)

with col1:
    with st.container(border=True):
        st.markdown("### 1 · Baseline image")
        st.caption("Choose the earlier image of the construction site.")
        before_file = st.file_uploader("Upload BEFORE image", type=["jpg", "jpeg", "png"], key="before_image")
with col2:
    with st.container(border=True):
        st.markdown("### 2 · Latest image")
        st.caption("Choose the later image from a comparable viewpoint.")
        after_file = st.file_uploader("Upload AFTER image", type=["jpg", "jpeg", "png"], key="after_image")


# ============================================================
# IMAGE LOADING
# ============================================================

def load_image(uploaded_file):
    """Load uploaded image and convert RGB to OpenCV BGR."""

    image = Image.open(uploaded_file).convert("RGB")

    image_rgb = np.array(image)

    image_bgr = cv2.cvtColor(
        image_rgb,
        cv2.COLOR_RGB2BGR
    )

    return image_bgr


# ============================================================
# IMAGE ALIGNMENT
# ============================================================

def align_images(before, after):
    """
    Align AFTER image to BEFORE image using ORB features.
    If alignment fails, return the original AFTER image.
    """

    gray_before = cv2.cvtColor(
        before,
        cv2.COLOR_BGR2GRAY
    )

    gray_after = cv2.cvtColor(
        after,
        cv2.COLOR_BGR2GRAY
    )

    orb = cv2.ORB_create(
        nfeatures=2000
    )

    kp1, des1 = orb.detectAndCompute(
        gray_before,
        None
    )

    kp2, des2 = orb.detectAndCompute(
        gray_after,
        None
    )

    if des1 is None or des2 is None:
        return after

    if len(kp1) < 10 or len(kp2) < 10:
        return after

    matcher = cv2.BFMatcher(
        cv2.NORM_HAMMING,
        crossCheck=True
    )

    matches = matcher.match(
        des1,
        des2
    )

    if len(matches) < 10:
        return after

    matches = sorted(
        matches,
        key=lambda x: x.distance
    )

    good_matches = matches[
        :min(100, len(matches))
    ]

    points_before = np.float32(
        [
            kp1[m.queryIdx].pt
            for m in good_matches
        ]
    ).reshape(-1, 1, 2)

    points_after = np.float32(
        [
            kp2[m.trainIdx].pt
            for m in good_matches
        ]
    ).reshape(-1, 1, 2)

    matrix, mask = cv2.findHomography(
        points_after,
        points_before,
        cv2.RANSAC,
        5.0
    )

    if matrix is None:
        return after

    height, width = before.shape[:2]

    aligned = cv2.warpPerspective(
        after,
        matrix,
        (width, height)
    )

    return aligned


# ============================================================
# REMOVE SMALL REGIONS
# ============================================================

def remove_small_regions(binary, minimum_area):
    """Remove small connected components."""

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        binary,
        connectivity=8
    )

    cleaned = np.zeros_like(binary)

    for label in range(1, num_labels):

        area = stats[
            label,
            cv2.CC_STAT_AREA
        ]

        if area >= minimum_area:
            cleaned[labels == label] = 255

    return cleaned


# ============================================================
# CONSTRUCTION CHANGE DETECTION
# ============================================================

def detect_changes(
    before,
    after,
    threshold,
    minimum_area
):
    """
    Detect significant visual changes between BEFORE and AFTER images.
    """

    gray_before = cv2.cvtColor(
        before,
        cv2.COLOR_BGR2GRAY
    )

    gray_after = cv2.cvtColor(
        after,
        cv2.COLOR_BGR2GRAY
    )

    # Reduce image noise
    gray_before = cv2.GaussianBlur(
        gray_before,
        (5, 5),
        0
    )

    gray_after = cv2.GaussianBlur(
        gray_after,
        (5, 5),
        0
    )

    # Absolute difference
    difference = cv2.absdiff(
        gray_before,
        gray_after
    )

    # Threshold
    _, binary = cv2.threshold(
        difference,
        threshold,
        255,
        cv2.THRESH_BINARY
    )

    # Morphological filtering
    kernel = np.ones(
        (5, 5),
        np.uint8
    )

    binary = cv2.morphologyEx(
        binary,
        cv2.MORPH_OPEN,
        kernel
    )

    binary = cv2.morphologyEx(
        binary,
        cv2.MORPH_CLOSE,
        kernel
    )

    # Remove small regions
    cleaned = remove_small_regions(
        binary,
        minimum_area
    )

    # Calculate change percentage
    changed_pixels = np.count_nonzero(
        cleaned
    )

    total_pixels = cleaned.size

    change_percentage = (
        changed_pixels / total_pixels
    ) * 100

    # ========================================================
    # FIND SIGNIFICANT REGIONS
    # ========================================================

    contours, _ = cv2.findContours(
        cleaned,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    boxed = after.copy()

    region_count = 0

    for contour in contours:

        area = cv2.contourArea(
            contour
        )

        if area >= minimum_area:

            x, y, w, h = cv2.boundingRect(
                contour
            )

            cv2.rectangle(
                boxed,
                (x, y),
                (x + w, y + h),
                (0, 0, 255),
                2
            )

            region_count += 1

    # ========================================================
    # HIGHLIGHT CHANGES
    # ========================================================

    highlight = after.copy()

    highlight[cleaned > 0] = (
        0,
        0,
        255
    )

    highlighted = cv2.addWeighted(
        after,
        0.75,
        highlight,
        0.25,
        0
    )

    return (
        cleaned,
        boxed,
        highlighted,
        change_percentage,
        region_count
    )


# ============================================================
# PROGRESS ANALYSIS
# ============================================================

def analyze_progress(change_percentage):
    """
    Classify construction progress using detected visual change.

    This is a heuristic visual estimate and not a certified
    construction scheduling measurement.
    """

    if change_percentage < 5:

        status = "LOW VISUAL CHANGE"

        explanation = (
            "Very little significant visual change was detected "
            "between the BEFORE and AFTER images."
        )

        score = 20

    elif change_percentage < 15:

        status = "LIMITED VISUAL CHANGE"

        explanation = (
            "Some construction changes were detected, but "
            "visible progress appears limited."
        )

        score = 45

    elif change_percentage < 30:

        status = "MODERATE VISUAL CHANGE"

        explanation = (
            "A noticeable amount of visual construction "
            "change was detected."
        )

        score = 70

    else:

        status = "HIGH VISUAL CHANGE"

        explanation = (
            "A substantial amount of visual change was "
            "detected between the two drone images."
        )

        score = 90

    return status, explanation, score


# ============================================================
# PDF REPORT
# ============================================================

def generate_pdf(
    change_percentage,
    status,
    explanation,
    score,
    regions
):
    """Generate PDF report in memory."""

    buffer = BytesIO()

    document = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=40,
        leftMargin=40,
        topMargin=40,
        bottomMargin=40
    )

    styles = getSampleStyleSheet()

    story = []

    story.append(
        Paragraph(
            "Smart Drone Construction Progress Report",
            styles["Title"]
        )
    )

    story.append(
        Spacer(1, 20)
    )

    story.append(
        Paragraph(
            "Construction Analysis",
            styles["Heading2"]
        )
    )

    story.append(
        Spacer(1, 10)
    )

    data = [
        ["Metric", "Result"],
        [
            "Detected Change",
            f"{change_percentage:.2f}%"
        ],
        [
            "Estimated Progress Score",
            f"{score}%"
        ],
        [
            "Significant Change Regions",
            str(regions)
        ],
        [
            "Project Status",
            status
        ]
    ]

    table = Table(
        data,
        colWidths=[220, 220]
    )

    table.setStyle(
        TableStyle(
            [
                (
                    "BACKGROUND",
                    (0, 0),
                    (-1, 0),
                    colors.lightgrey
                ),
                (
                    "FONTNAME",
                    (0, 0),
                    (-1, 0),
                    "Helvetica-Bold"
                ),
                (
                    "GRID",
                    (0, 0),
                    (-1, -1),
                    1,
                    colors.grey
                ),
                (
                    "PADDING",
                    (0, 0),
                    (-1, -1),
                    8
                )
            ]
        )
    )

    story.append(table)

    story.append(
        Spacer(1, 20)
    )

    story.append(
        Paragraph(
            "Analysis",
            styles["Heading2"]
        )
    )

    story.append(
        Paragraph(
            explanation,
            styles["Normal"]
        )
    )

    story.append(
        Spacer(1, 20)
    )

    story.append(
        Paragraph(
            "Disclaimer: This report is based on visual differences "
            "between drone images. Lighting, weather, shadows, "
            "camera position, vehicles, and temporary objects may "
            "affect the result. The result should be considered a "
            "visual estimate rather than a professional construction "
            "schedule assessment.",
            styles["Normal"]
        )
    )

    document.build(story)

    buffer.seek(0)

    return buffer.getvalue()


# ============================================================
# MAIN APPLICATION
# ============================================================

if before_file is not None and after_file is not None:

    try:

        # ----------------------------------------------------
        # Load images
        # ----------------------------------------------------

        before = load_image(
            before_file
        )

        after = load_image(
            after_file
        )

        # ----------------------------------------------------
        # Resize
        # ----------------------------------------------------

        before, after = resize_images(
            before,
            after
        )

        # ----------------------------------------------------
        # Display uploaded images
        # ----------------------------------------------------

        st.divider()

        st.subheader(
            "📷 Uploaded Drone Images"
        )

        col1, col2 = st.columns(2)

        with col1:

            st.image(
                cv2.cvtColor(
                    before,
                    cv2.COLOR_BGR2RGB
                ),
                caption="BEFORE",
                use_container_width=True
            )

        with col2:

            st.image(
                cv2.cvtColor(
                    after,
                    cv2.COLOR_BGR2RGB
                ),
                caption="AFTER",
                use_container_width=True
            )

        # ----------------------------------------------------
        # Process images
        # ----------------------------------------------------

        with st.spinner(
            "🔄 Aligning and analyzing drone images..."
        ):

            aligned_after = align_images(
                before,
                after
            )

            (
                difference_mask,
                boxed_image,
                highlighted_image,
                change_percentage,
                region_count
            ) = detect_changes(
                before,
                aligned_after,
                diff_threshold,
                min_area
            )

        # ----------------------------------------------------
        # Analyze
        # ----------------------------------------------------

        (
            status,
            explanation,
            progress_score
        ) = analyze_progress(
            change_percentage
        )

        # ----------------------------------------------------
        # Results overview
        # ----------------------------------------------------

        st.divider()
        st.markdown("## Analysis overview")
        st.caption("These figures summarize detected visual differences, not verified construction completion.")

        metric1, metric2, metric3, metric4 = st.columns(4)
        metric1.metric("Changed pixels", f"{change_percentage:.2f}%")
        metric2.metric("Visual change score", f"{progress_score}/100")
        metric3.metric("Detected regions", f"{region_count:,}")
        metric4.metric("Compared image size", f"{before.shape[1]} × {before.shape[0]} px")

        st.markdown(f'<div class="status-box">{status}</div>', unsafe_allow_html=True)
        st.write(explanation)
        st.progress(progress_score / 100, text="Heuristic visual-change indicator")

        if before.shape[:2] != after.shape[:2]:
            st.warning("The uploaded images had different dimensions. The AFTER image was fitted to the BEFORE image canvas while preserving its aspect ratio. Padding or viewpoint differences can affect the comparison.")

        st.info(
            "Visual change is not the same as construction progress. Lighting, shadows, "
            "weather, camera angle, moving equipment and temporary objects can all create "
            "differences. This tool does not determine schedule delay."
        )

        overview_tab, compare_tab, method_tab = st.tabs(
            ["📷 Image comparison", "🔎 Change detection", "🧾 Method & interpretation"]
        )
        with overview_tab:
            image_left, image_right = st.columns(2)
            with image_left:
                st.markdown("**BEFORE · Baseline**")
                st.image(cv2.cvtColor(before, cv2.COLOR_BGR2RGB), use_container_width=True)
            with image_right:
                st.markdown("**AFTER · Latest**")
                st.image(cv2.cvtColor(aligned_after, cv2.COLOR_BGR2RGB), use_container_width=True)

        with compare_tab:
            mask_col, boxes_col = st.columns(2)
            with mask_col:
                st.markdown("**Difference mask**")
                st.image(difference_mask, caption="White pixels indicate detected visual differences.", use_container_width=True)
            with boxes_col:
                st.markdown("**Detected regions**")
                st.image(cv2.cvtColor(boxed_image, cv2.COLOR_BGR2RGB), caption="Rectangles mark detected regions on the AFTER image.", use_container_width=True)
            st.markdown("**Change overlay**")
            st.image(cv2.cvtColor(highlighted_image, cv2.COLOR_BGR2RGB), caption="Red overlay highlights pixels classified as changed.", use_container_width=True)

        with method_tab:
            st.markdown("**How to read this result**")
            st.write(
                "The application converts both images to grayscale, applies Gaussian blur, "
                "computes an absolute pixel difference, thresholds the result, filters small "
                "regions with morphological operations and connected-component area filtering, "
                "then counts the remaining changed pixels."
            )
            st.write(
                "The visual-change score is a fixed heuristic based on the percentage of changed "
                "pixels. It is not a trained construction-progress model, a probability, or a "
                "schedule-delay calculation."
            )
            st.markdown("**Current analysis settings**")
            st.write(f"- Change sensitivity threshold: **{diff_threshold}**\n- Minimum region area: **{min_area:,} pixels**")

        # ----------------------------------------------------
        # PDF
        # ----------------------------------------------------

        pdf_data = generate_pdf(
            change_percentage,
            status,
            explanation,
            progress_score,
            region_count
        )

        st.divider()

        st.subheader(
            "📄 Generate Report"
        )

        st.download_button(
            label="📥 Download Construction Report",
            data=pdf_data,
            file_name="construction_progress_report.pdf",
            mime="application/pdf"
        )

    except Exception as error:

        st.error("Unable to process these images. Please check that both files are valid JPG or PNG images.")
        with st.expander("Technical details"):
            st.exception(error)

else:
    st.info("Upload both images above to begin your comparison.")
    st.markdown("### Analysis workflow")
    steps = st.columns(4)
    workflow = [
        ("01", "Upload", "Add baseline and latest site images."),
        ("02", "Align", "Match image geometry and viewpoint."),
        ("03", "Compare", "Detect and highlight pixel-level differences."),
        ("04", "Report", "Review findings and download a PDF summary."),
    ]
    for column, (number, title, description) in zip(steps, workflow):
        with column:
            with st.container(border=True):
                st.caption(number)
                st.markdown(f"**{title}**")
                st.caption(description)
