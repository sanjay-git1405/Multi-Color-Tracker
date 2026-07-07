import cv2
import numpy as np

# 1. Load the static image
image_path = 'test_photo.jpg'  # MAKE SURE THIS MATCHES YOUR IMAGE NAME
frame = cv2.imread(image_path)

if frame is None:
    print(f"Error: Could not find an image named '{image_path}' in this folder.")
    exit()

# Resize the image so it fits on your screen (optional, but highly recommended for high-res photos)
frame = cv2.resize(frame, (800, 600))
hsv_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

# 2. Define the colors we want the computer to search for
colors_to_track = {
    "Red": [np.array([160, 100, 100]), np.array([180, 255, 255]), (0, 0, 255)],
    "Green": [np.array([40, 50, 50]), np.array([90, 255, 255]), (0, 255, 0)],
    "Blue": [np.array([90, 50, 50]), np.array([130, 255, 255]), (255, 0, 0)],
    "Yellow": [np.array([20, 100, 100]), np.array([35, 255, 255]), (0, 255, 255)],
    "Orange": [np.array([5, 100, 100]), np.array([15, 255, 255]), (0, 165, 255)],
    "Purple": [np.array([130, 50, 50]), np.array([160, 255, 255]), (255, 0, 255)]
}

# Create a list to keep track of what we find
detected_colors = []

# 3. Scan the image for each color
print("--- Scanning Image ---")
for color_name, values in colors_to_track.items():
    lower_bound = values[0]
    upper_bound = values[1]
    box_color = values[2]

    # Create mask and clean it up
    mask = cv2.inRange(hsv_frame, lower_bound, upper_bound)
    mask = cv2.erode(mask, None, iterations=2)
    mask = cv2.dilate(mask, None, iterations=2)

    # Find contours
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    color_found = False
    for contour in contours:
        # Only count it if it's a decently sized object
        if cv2.contourArea(contour) > 800:
            color_found = True
            
            # Draw the box and label on the image
            x, y, w, h = cv2.boundingRect(contour)
            cv2.rectangle(frame, (x, y), (x + w, y + h), box_color, 2)
            cv2.putText(frame, color_name, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, box_color, 2)

    # If we found at least one large object of this color, add it to our report list
    if color_found:
        detected_colors.append(color_name)

# 4. Print the final report to the terminal
print("\n--- Scan Complete ---")
if len(detected_colors) > 0:
    print(f"Colors detected in the provided photo: {', '.join(detected_colors)}")
else:
    print("No matching colors were detected in this photo.")

# 5. Show the final processed image on the screen
cv2.imshow("Photo Analyzer Result", frame)

# Wait infinitely until the user presses 'q' or any key, then close
cv2.waitKey(0)
cv2.destroyAllWindows()