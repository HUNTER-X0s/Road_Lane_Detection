
#old code :- This code runs but cant detect lines.....

# import cv2
# import numpy as np
# import matplotlib.pyplot as plt

# # Step 1) Load image
# img = cv2.imread("test_lane.jpg")
# img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

# # Step 2) Gray Scale
# gray_img = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
# gray_img = cv2.dilate(gray_img, kernel=np.ones((5, 5), np.uint8))

# # Step 3) Canny
# canny = cv2.Canny(gray_img, 100, 200)

# # Step 4) define ROI Vertices
# roi_vertices = [(270, 670), (600, 400), (1127, 712)]


# # Step 5) define ROI function
# def roi(image, vertices):
#     mask = np.zeros_like(image)
#     mask_color = 255
#     cv2.fillPoly(mask, vertices, mask_color)
#     masked_img = cv2.bitwise_and(image, mask)
#     return masked_img


# # Step 6) ROI Image
# roi_image = roi(canny, np.array([roi_vertices], np.int32))

# # Step 7) Apply Hough Lines P Method on ROI Image
# lines = cv2.HoughLinesP(roi_image, 1, np.pi/180, 100, minLineLength=100, maxLineGap=10)


# # Step 8) Draw Hough lines
# def draw_lines(image, hough_lines):
#     if hough_lines is None:
#         print("No lines detected.")
#         return image  # Just return original image

#     for line in hough_lines:
#         x1, y1, x2, y2 = line[0]
#         cv2.line(image, (x1, y1), (x2, y2), (0, 255, 0), 2)

#     return image


# final_img = draw_lines(img, lines)  # Result

# plt.imshow(final_img)
# plt.xticks([])
# plt.yticks([])
# plt.show()



# New code :- This new code runs and detects 496 lines.....

import cv2
import numpy as np
import matplotlib.pyplot as plt
import os

print("Files:", os.listdir())

# Load and validate image
img = cv2.imread("test_lane.jpg")
if img is None:
    print("❌ Image not found.")
    exit()

img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

# Step 1: Grayscale + Histogram Equalization
gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
equalized = cv2.equalizeHist(gray)

# Step 2: Blur (optional) and Canny (more sensitive)
blur = cv2.GaussianBlur(equalized, (5, 5), 0)
edges = cv2.Canny(blur, 30, 100)  # Lowered thresholds for faint dashed lines

# Step 3: Region of Interest
height, width = edges.shape
roi_vertices = np.array([[
    (100, height),
    (width // 2 - 100, height // 2),
    (width // 2 + 100, height // 2),
    (width - 100, height)
]], dtype=np.int32)

def apply_roi(image, vertices):
    mask = np.zeros_like(image)
    cv2.fillPoly(mask, vertices, 255)
    return cv2.bitwise_and(image, mask)

roi_edges = apply_roi(edges, roi_vertices)

# Step 4: Hough Transform (sensitive for dashed lines)
lines = cv2.HoughLinesP(
    roi_edges,
    rho=1,
    theta=np.pi / 180,
    threshold=20,
    minLineLength=30,
    maxLineGap=50
)

# Step 5: Draw the lines
output = img_rgb.copy()
if lines is not None:
    print(f"✅ Detected {len(lines)} lines.")
    for line in lines:
        x1, y1, x2, y2 = line[0]
        cv2.line(output, (x1, y1), (x2, y2), (0, 255, 0), 3)
else:
    print("⚠️ Still no lines detected.")

# Step 6: Display result
plt.imshow(output)
plt.title("Lane Detection Output (Enhanced)")
plt.axis("off")
plt.show()


