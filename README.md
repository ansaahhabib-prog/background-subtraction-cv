# Background Subtraction using Computer Vision

## Overview
This project implements a real-time background subtraction system using classical
computer vision techniques. The system detects moving objects in video streams
by separating foreground from background using the MOG2 algorithm.

The project was developed as an academic Computer Vision project to understand
motion detection and background modeling techniques.

## Methodology
The system performs the following steps:
- Video capture using a webcam or synthetic frames
- Background modeling using MOG2 background subtractor
- Foreground mask generation
- Noise removal using morphological operations
- Contour detection and bounding box visualization

## Technologies Used
- Python
- OpenCV
- NumPy

## Project Structure
- src/ : Source code
- data/ : Input description
- results/ : Sample outputs

## How to Run
1. Install dependencies:
   pip install -r requirements.txt
2. Run the script:
   python src/background_subtraction.py

## Results
The system successfully detects moving objects and visualizes them
using bounding boxes and foreground masks in real time.

## Future Improvements
- Integration of adaptive thresholding
- Comparison with deep learning-based background subtraction
- Performance evaluation on real-world datasets
