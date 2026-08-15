import streamlit as st
import cv2
import numpy as np
from PIL import Image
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
        .main-title {
            font-size: 42px;
            font-weight: 700;
            text-align: center;
            margin-bottom: 10px;
        }

        .subtitle {
            text-align: center;
            color: #666666;
            font-size: 18px;
            margin-bottom: 30px;
        }

        .status-box {
            padding: 20px;
            border-radius: 12px;
            text-align: center;
            font-size: 24px;
            font-weight: bold;
            margin: 15px 0;
        }
    </style>
    """,
    unsafe_allow_html=True
)


# ============================================================
# HEADER
# ============================================================

st.markdown(
    '<div class="main-title">🚀 Smart Drone Construction Delay Detector</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Analyze BEFORE and AFTER drone images to estimate construction progress.'
    '</div>',
    unsafe_allow_html=True
)


# ============================================================
# SIDEBAR
# ============================================================

st.sidebar.header("⚙️ Analysis Settings")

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

st.sidebar.info(
    "Lower sensitivity values detect smaller visual changes. "
    "Increase the minimum change area to remove small noisy regions."
)


# ============================================================
# FILE UPLOADERS
# ============================================================

col1, col2 = st.columns(2)

with col1:
    before_file = st.file_uploader(
        "📷 Upload BEFORE Drone Image",
        type=["jpg", "jpeg", "png"],
        key="before_image"
    )

with col2:
    after_file = st.file_uploader(
        "📷 Upload AFTER Drone Image",
        type=["jpg", "jpeg", "png"],
        key="after_image"
    )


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
# IMAGE RESIZING
# ============================================================

def resize_images(before, after):
    """Resize AFTER image to BEFORE image dimensions."""

    height, width = before.shape[:2]

    after = cv2.resize(
        after,
        (width, height),
        interpolation=cv2.INTER_AREA
    )

    return before, after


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

        status = "🔴 HIGH DELAY"

        explanation = (
            "Very little significant visual change was detected "
            "between the BEFORE and AFTER images."
        )

        score = 20

    elif change_percentage < 15:

        status = "🟠 MODERATE DELAY"

        explanation = (
            "Some construction changes were detected, but "
            "visible progress appears limited."
        )

        score = 45

    elif change_percentage < 30:

        status = "🟡 ACCEPTABLE PROGRESS"

        explanation = (
            "A noticeable amount of visual construction "
            "change was detected."
        )

        score = 70

    else:

        status = "🟢 GOOD PROGRESS"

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
        # Results
        # ----------------------------------------------------

        st.divider()

        st.subheader(
            "📊 Construction Analysis"
        )

        col1, col2, col3 = st.columns(3)

        with col1:

            st.metric(
                "Detected Change",
                f"{change_percentage:.2f}%"
            )

        with col2:

            st.metric(
                "Progress Score",
                f"{progress_score}%"
            )

        with col3:

            st.metric(
                "Changed Regions",
                region_count
            )

        st.markdown(
            f"""
            <div class="status-box">
                {status}
            </div>
            """,
            unsafe_allow_html=True
        )

        st.write(
            explanation
        )

        # ----------------------------------------------------
        # Progress
        # ----------------------------------------------------

        st.subheader(
            "📈 Estimated Progress"
        )

        st.progress(
            progress_score / 100
        )

        # ----------------------------------------------------
        # Difference Mask
        # ----------------------------------------------------

        st.divider()

        st.subheader(
            "🔍 Detected Change Areas"
        )

        col1, col2 = st.columns(2)

        with col1:

            st.image(
                difference_mask,
                caption="White = Significant Change",
                use_container_width=True
            )

        with col2:

            st.image(
                cv2.cvtColor(
                    boxed_image,
                    cv2.COLOR_BGR2RGB
                ),
                caption="Detected Change Regions",
                use_container_width=True
            )

        # ----------------------------------------------------
        # Highlighted Image
        # ----------------------------------------------------

        st.subheader(
            "🎯 Construction Change Highlight"
        )

        st.image(
            cv2.cvtColor(
                highlighted_image,
                cv2.COLOR_BGR2RGB
            ),
            caption="Red = Detected Change",
            use_container_width=True
        )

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

        st.error(
            "❌ Unable to process the uploaded images."
        )

        st.exception(error)

else:

    st.info(
        "👆 Upload both BEFORE and AFTER drone images "
        "to start the analysis."
    )

    st.markdown(
        """
        ### How it works

        1. Upload a BEFORE drone image.
        2. Upload an AFTER drone image.
        3. The application aligns the images.
        4. Image differences are detected.
        5. Small noise regions are removed.
        6. Significant construction changes are identified.
        7. A progress score is calculated.
        8. A PDF construction report can be downloaded.
        """
    )
