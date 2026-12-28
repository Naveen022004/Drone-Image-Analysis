# Drone Image Analysis

A Streamlit and OpenCV application for comparing **before-and-after drone images** of a construction site. It aligns the image geometry, detects pixel-level visual differences, highlights changed regions, and generates a downloadable PDF summary.

> **Important:** This project provides an experimental visual-change estimate. It does not verify construction completion, calculate schedule delay, or replace a site engineer's inspection. Lighting, shadows, weather, camera position, moving equipment, and temporary objects can affect the results.

## Features

- Upload baseline (BEFORE) and latest (AFTER) JPG or PNG images.
- Align the AFTER image to the BEFORE image using ORB feature matching and homography when enough matching features are available.
- Fit images to a common canvas without stretching their aspect ratio.
- Detect visual differences with grayscale conversion, Gaussian blur, absolute difference, thresholding, morphological filtering, and connected-component area filtering.
- Review a difference mask, detected regions, and a red change overlay.
- Adjust change sensitivity and minimum region area.
- View a concise analysis summary and download a PDF report.

## How the analysis works

1. Load the two uploaded images and convert them to OpenCV BGR arrays.
2. Resize/fit the AFTER image to the BEFORE image canvas while preserving aspect ratio.
3. Attempt feature-based alignment using ORB keypoints and a RANSAC homography. If alignment cannot be estimated, the original fitted AFTER image is used.
4. Convert both images to grayscale and blur them to reduce small noise.
5. Calculate absolute pixel differences and apply a configurable threshold.
6. Apply morphological opening/closing and remove connected regions smaller than the selected minimum area.
7. Calculate the percentage of pixels remaining in the filtered difference mask and count detected regions.
8. Generate visual outputs and a PDF summary.

The displayed **visual-change score** is a simple heuristic based on the changed-pixel percentage. It is not a trained machine-learning prediction, a calibrated probability, or a measurement of construction progress or delay.

## Run locally

Python 3.10–3.12 is recommended.

```bash
git clone https://github.com/Naveen022004/Drone-Image-Analysis.git
cd Drone-Image-Analysis

python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS/Linux:
# source .venv/bin/activate

python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

Open the local URL printed by Streamlit (normally http://localhost:8501).

## Controls

| Control | Purpose |
|---|---|
| Change Sensitivity | Pixel-difference threshold. Lower values detect subtler changes. |
| Minimum Change Area | Removes small detected regions below this pixel area. |

For a useful comparison, use images of the same site captured from a similar altitude, angle, orientation, and lighting condition. A large viewpoint or lighting change can dominate the visual difference.

## Tests

Run the geometry helper tests:

```bash
python -m unittest discover -s tests -v
```

The GitHub Actions workflow also compiles the Python files, runs the unit tests, and starts Streamlit to check its health endpoint.

## Project structure

```text
Drone-Image-Analysis/
├── app.py
├── image_geometry.py
├── requirements.txt
├── tests/
│   └── test_image_geometry.py
└── .github/
    └── workflows/
        └── streamlit-smoke.yml
```

## Limitations

- Pixel differences can be caused by shadows, clouds, lighting, weather, vegetation, vehicles, workers, or camera movement.
- ORB alignment may fail when images have few shared visual features; in that case, the application continues without feature-based alignment.
- The percentage of changed pixels is not equivalent to percentage of construction completed.
- The application does not connect to a project schedule, BIM model, GPS survey, or verified site-progress dataset.
- PDF results are generated from the current analysis only; uploads and reports are not stored in a database.

## Tech stack

- Python
- Streamlit
- OpenCV
- NumPy
- Pillow
- ReportLab

## License

Add a license file if you intend to distribute or reuse this project publicly.
