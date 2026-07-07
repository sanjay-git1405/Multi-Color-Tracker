# Interactive Multi-Color Tracker & Air Writing Canvas

## Project Overview
This project is an advanced Computer Vision application built with Python and OpenCV. It features an event-driven, real-time object tracker that allows users to dynamically select colors to track via mouse clicks, producing a fading "Air Writing" light trail. It also includes a secondary module for static image color analysis.

## Core Features
* **Click-to-Track Calibration:** Instead of hardcoding color bounds, the program dynamically calculates HSV ranges based on the exact pixel clicked by the user.
* **Multi-Object Tracking:** Capable of tracking multiple different colored objects simultaneously without dropping frames.
* **Air Writing (Light Trails):** Utilizes a double-ended queue (`deque`) to retain the historical coordinates of tracked objects, rendering a fading trail to visualize movement paths.
* **Static Image Analysis:** A separate module that scans static photographs to detect, label, and report specific pre-defined colors.
* **Screen Clearing:** A keyboard-bound event that clears the program's memory and wipes the canvas clean.

## Technologies & Components Used
* **Python:** The core programming language.
* **OpenCV (`cv2`):** Used for all image processing, including color space conversion, contour detection, morphological operations, and drawing bounding boxes/lines.
* **NumPy:** Used for high-performance array manipulation, specifically for defining strict mathematical boundaries for the HSV color spaces.
* **Collections (`deque`):** A Python data structure used for short-term memory management to create the light trails.

## How the Code Works (Under the Hood)
1. **Event-Driven Input:** The program utilizes `cv2.setMouseCallback` to listen for `LBUTTONDOWN` events. When triggered, it extracts the target pixel, calculates a custom `+15/-15` Hue range, and injects it into a tracking dictionary.
2. **Color Segmentation:** Every frame is converted from BGR to HSV. The program uses `cv2.inRange` to create a binary mask of the target colors.
3. **Noise Reduction:** Morphological operations (`cv2.erode` and `cv2.dilate`) are applied to the mask to eliminate background static and smooth the edges of the detected object.
4. **Center Point Calculation:** `cv2.findContours` identifies the boundaries of the object, and `cv2.moments` calculates the exact mathematical center point (centroid) of that area.
5. **State Retention:** The center point is appended to a `deque` limited to 30 items. A `for` loop iterates through this memory array, using `cv2.line` with a dynamically shrinking thickness to draw the fading tail.