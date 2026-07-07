import cv2
import numpy as np
from collections import deque

# 1. Global Dictionary to store our dynamically added objects
# It will store the HSV bounds, the BGR draw color, and the light trail memory
tracked_objects = {}
object_counter = 1

# 2. The Mouse Event Listener
def click_to_track(event, x, y, flags, param):
    global object_counter
    
    # If the left mouse button is clicked
    if event == cv2.EVENT_LBUTTONDOWN:
        # Get the exact HSV value of the pixel clicked
        pixel_hsv = hsv_frame[y, x]
        h, s, v = pixel_hsv
        
        # Create a dynamic range around that specific pixel
        lower_bound = np.array([max(0, h - 15), max(50, s - 50), max(50, v - 50)])
        upper_bound = np.array([min(179, h + 15), 255, 255])
        
        # Convert that single HSV pixel back to BGR so we can color-match our drawing box/trail
        bgr_pixel = cv2.cvtColor(np.uint8([[[h, s, v]]]), cv2.COLOR_HSV2BGR)[0][0]
        draw_color = (int(bgr_pixel[0]), int(bgr_pixel[1]), int(bgr_pixel[2]))
        
        # Add the new object to our tracking dictionary
        name = f"Object {object_counter}"
        tracked_objects[name] = {
            "bounds": [lower_bound, upper_bound],
            "bgr": draw_color,
            "trail": deque(maxlen=30) # Remembers the last 30 positions for the trail
        }
        print(f"Locked onto {name}")
        object_counter += 1

# 3. Setup Camera and Link the Window
cap = cv2.VideoCapture(0)

# We MUST name the window first, so we can attach the mouse listener to it
window_name = "Advanced Interactive Tracker"
cv2.namedWindow(window_name)
cv2.setMouseCallback(window_name, click_to_track)

while True:
    success, frame = cap.read()
    if not success:
        break
        
    frame = cv2.flip(frame, 1)
    
    # We declare hsv_frame as global so our mouse click function can read it
    global hsv_frame 
    hsv_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    
    # 4. Loop through any objects we have clicked on
    for name, data in tracked_objects.items():
        # Create the mask using the dynamically generated bounds
        mask = cv2.inRange(hsv_frame, data["bounds"][0], data["bounds"][1])
        mask = cv2.erode(mask, None, iterations=2)
        mask = cv2.dilate(mask, None, iterations=2)
        
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        center = None
        
        if len(contours) > 0:
            # Only focus on the largest contour matching this color
            largest_contour = max(contours, key=cv2.contourArea)
            
            if cv2.contourArea(largest_contour) > 500:
                # Draw the bounding box
                x, y, w, h = cv2.boundingRect(largest_contour)
                cv2.rectangle(frame, (x, y), (x + w, y + h), data["bgr"], 2)
                cv2.putText(frame, name, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, data["bgr"], 2)
                
                # Use Moments to find the exact mathematical center of the object
                M = cv2.moments(largest_contour)
                center = (int(M["m10"] / M["m00"]), int(M["m01"] / M["m00"]))
        
        # Append the center point to our deque (Even if it is 'None', this breaks the trail line if the object is hidden)
        data["trail"].append(center)
        
        # 5. Draw the Light Trail
        for i in range(1, len(data["trail"])):
            # If there is a break in the trail, skip drawing a line
            if data["trail"][i - 1] is None or data["trail"][i] is None:
                continue
            
            # Make the line thinner the further back in history it goes
            thickness = int(np.sqrt(30 / float(i + 1)) * 2.5)
            cv2.line(frame, data["trail"][i - 1], data["trail"][i], data["bgr"], thickness)
            
    # Display the final frame
    cv2.imshow(window_name, frame)
    
    # Exit on 'q'
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break
    # Clear screen on 'c'
    if cv2.waitKey(1) & 0xFF == ord('c'):
        tracked_objects.clear()
        print("Screen Cleared!")

cap.release()
cv2.destroyAllWindows()