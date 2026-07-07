import cv2
import numpy as np

# 1. Open your webcam (0 is usually the default laptop camera)
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: Could not open webcam.")
    exit()

# 2. Define our colors using a Dictionary
# Format: "Color Name": [lower_HSV, upper_HSV, Bounding_Box_BGR_Color]
colors_to_track = {
    "Red": [np.array([160, 100, 100]), np.array([180, 255, 255]), (0, 0, 255)],
    "Green": [np.array([40, 50, 50]), np.array([90, 255, 255]), (0, 255, 0)],
    "Blue": [np.array([90, 50, 50]), np.array([130, 255, 255]), (255, 0, 0)],
    "Yellow": [np.array([20, 100, 100]), np.array([35, 255, 255]), (0, 255, 255)],
    "Orange": [np.array([5, 100, 100]), np.array([15, 255, 255]), (0, 165, 255)],
    "Purple": [np.array([130, 50, 50]), np.array([160, 255, 255]), (255, 0, 255)]
}

while True:
    success, frame = cap.read()
    if not success:
        break

    # Flip the frame so it acts like a mirror
    frame = cv2.flip(frame, 1)

    # Convert BGR to HSV
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    # 3. Loop through every color in our dictionary
    for color_name, values in colors_to_track.items():
        lower_bound = values[0]
        upper_bound = values[1]
        box_color = values[2]

        # Create a mask for this specific color
        mask = cv2.inRange(hsv, lower_bound, upper_bound)

        # Optional: Clean up the mask to remove tiny specs of noise
        # (This makes the tracking much smoother)
        mask = cv2.erode(mask, None, iterations=2)
        mask = cv2.dilate(mask, None, iterations=2)

        # Find the contours on the mask
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        for contour in contours:
            area = cv2.contourArea(contour)

            # Filter out background noise
            if area > 1000:  # Increased to 1000 so it only detects distinct objects
                # Get the bounding box coordinates
                x, y, w, h = cv2.boundingRect(contour)

                # Draw the bounding box using the specific color we assigned
                cv2.rectangle(frame, (x, y), (x + w, y + h), box_color, 2)
                
                # Draw the text label
                cv2.putText(frame, color_name, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, box_color, 2)

    # 4. Display the video
    cv2.imshow("Multi-Color Tracker", frame)

    # 5. Exit on 'q'
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()