
import cv2
import numpy as np

# Initialize MOG2 background subtractor for adaptive background modeling
bg_subtractor = cv2.createBackgroundSubtractorMOG2(
    history=500,        # Number of frames used to build the background model
    varThreshold=16,    # Threshold for foreground segmentation
    detectShadows=True  # Enable shadow detection
)

# Initialize video capture (webcam)
cap = cv2.VideoCapture(0)

# Fallback: generate synthetic video frames if camera is unavailable
if not cap.isOpened():
    print("Camera not available. Using synthetic video frames.")

    width, height = 640, 480
    synthetic_frames = []

    for i in range(100):
        frame = np.random.randint(0, 255, (height, width, 3), dtype=np.uint8)
        cv2.rectangle(frame, (i * 5, 100), (i * 5 + 50, 200), (255, 0, 0), -1)
        synthetic_frames.append(frame)

    for frame in synthetic_frames:
        fg_mask = bg_subtractor.apply(frame)

        cv2.imshow("Synthetic Frame", frame)
        cv2.imshow("Foreground Mask", fg_mask)

        if cv2.waitKey(30) & 0xFF == ord('q'):
            break

    cv2.destroyAllWindows()
    exit()

print("Video stream started. Press 'q' to exit.")

# Main processing loop
while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Standardize frame size for consistent processing speed
    frame = cv2.resize(frame, (640, 480))

    # Apply background subtraction
    fg_mask = bg_subtractor.apply(frame)

    # Remove shadow pixels (shadow value = 127)
    fg_mask[fg_mask == 127] = 0

    # Morphological opening to reduce noise in foreground mask
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, kernel)

    # Detect contours representing moving objects
    contours, _ = cv2.findContours(
        fg_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    # Draw bounding boxes around significant detected objects
    for contour in contours:
        if cv2.contourArea(contour) > 500:  # Noise filtering threshold
            x, y, w, h = cv2.boundingRect(contour)
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

    # Display original frame and foreground mask
    cv2.imshow("Detected Objects", frame)
    cv2.imshow("Foreground Mask", fg_mask)

    # Display learned background model (if available)
    bg_model = bg_subtractor.getBackgroundImage()
    if bg_model is not None:
        cv2.imshow("Background Model", bg_model)

    # Exit on key press
    if cv2.waitKey(30) & 0xFF == ord('q'):
        break

# Release resources
cap.release()
cv2.destroyAllWindows()
