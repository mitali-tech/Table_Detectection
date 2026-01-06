import cv2
import numpy as np

# Load image
#img = cv2.imread("Data_OpenCV.jpeg")
img = cv2.imread("Open_CV.jpeg")
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# Threshold
gray = cv2.bitwise_not(gray)
thresh = cv2.adaptiveThreshold(
    gray, 255,
    cv2.ADAPTIVE_THRESH_MEAN_C,
    cv2.THRESH_BINARY,
    15, -2
)

# Detect Horizontal Lines
horizontal = thresh.copy()
h_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15,1))
horizontal = cv2.erode(horizontal, h_kernel)
horizontal = cv2.dilate(horizontal, h_kernel)

# Detect vertical lines
vertical = thresh.copy()
v_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1,15))
vertical = cv2.erode(vertical, v_kernel)
vertical = cv2.dilate(vertical, v_kernel)

# Combine Lines                   
table_mask = cv2.add(horizontal, vertical)

# Find countors (cells)
contours, _ = cv2.findContours(
    table_mask,
    cv2.RETR_TREE,
    cv2.CHAIN_APPROX_SIMPLE
)

cells = []


for cnt in contours:
    x, y, w, h = cv2.boundingRect(cnt)

    # Filter small noise
    if w > 60 and h > 25:
        cells.append((x, y, w, h))

        # Draw rectangle (visual check)
        cv2.rectangle(img, (x,y), (x+w, y+h), (0, 255, 0), 1)

# Sort top-to-bottom, left-to-right
cells = sorted(cells, key = lambda b: (b[1], b[0]))

# Print cell coordinates
print("Cell Coordinates:")
for i, (x, y, w, h) in enumerate(cells, start = 1):
    print(f"cell {i}: x{x}, y={y}, w{w}, h{h}")

print(type(v_kernel))

print("\nHorizontal Kernel:")
print(h_kernel)
print("Shape:", h_kernel.shape)

print("\nVertical Kernel:")
print(v_kernel)
print("Shape:", v_kernel.shape)

# Show results
cv2.imshow("Detected Cells", img)
cv2.waitKey(10000)
cv2.destroyAllWindows()