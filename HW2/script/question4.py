import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
from skimage.filters import threshold_multiotsu

# Handle paths whether running from HW2/ or HW2/script/
image_path = "../Flower.jpg"
output_dir = "."
os.makedirs(output_dir, exist_ok=True)

# =========================================================================
# QUESTION 4(a): Laplacian of Gaussian (LoG) Filter
# ========================================================================= 

# 1. Construct 5x5 integer grid for x, y in {-2, -1, 0, 1, 2}
x = np.arange(-2, 3)
y = np.arange(-2, 3)
X, Y = np.meshgrid(x, y)

# Compute squared distance r^2 = x^2 + y^2
r2 = X**2 + Y**2

# 2. Compute raw LoG kernel for sigma = 1
# Formula: \nabla^2 G(x, y) = ((r^2 - 2) / (2 * pi)) * exp(-r^2 / 2)
sigma = 1.0
LoG_raw = ((r2 - 2.0 * sigma**2) / (2.0 * np.pi * sigma**6)) * np.exp(-r2 / (2.0 * sigma**2))

print("\n--- Raw 5x5 LoG Kernel (sigma = 1) ---")
print(np.array2string(LoG_raw, precision=5, floatmode='fixed', suppress_small=True))
sum_raw = np.sum(LoG_raw)
print(f"Sum of raw kernel entries: {sum_raw:.5f}")

# 3. Shift the kernel so its entries sum to zero
mean_offset = sum_raw / 25.0
LoG_shifted = LoG_raw - mean_offset

print("\n--- Shifted 5x5 LoG Kernel (Sum = 0) ---")
print(np.array2string(LoG_shifted, precision=5, floatmode='fixed', suppress_small=True))
sum_shifted = np.sum(LoG_shifted)
print(f"Sum of shifted kernel entries: {sum_shifted:.5e}")

# 4. Read Flower.jpg and convert to grayscale
img_color = cv2.imread(image_path)
gray_img = cv2.cvtColor(img_color, cv2.COLOR_BGR2GRAY)

# 5. Convolve the grayscale image with the shifted LoG kernel
# Use cv2.filter2D with float64 to preserve negative and positive responses
log_response = cv2.filter2D(gray_img.astype(np.float64), -1, LoG_shifted)

# Visualization 1: Shift by 128 so flat areas (0 response) display as neutral gray
log_vis_centered = np.clip(log_response + 128, 0, 255).astype(np.uint8)

# Visualization 2: Absolute response |response| to highlight edge intensity
log_vis_abs = np.clip(np.abs(log_response), 0, 255).astype(np.uint8)

cv2.imwrite(os.path.join(output_dir, "log_filtered_centered.png"), log_vis_centered)
cv2.imwrite(os.path.join(output_dir, "log_filtered_abs.png"), log_vis_abs)

fig, axes = plt.subplots(1, 3, figsize=(15, 5))

axes[0].imshow(gray_img, cmap='gray')
axes[0].set_title("Original Grayscale Image", fontsize=12)
axes[0].axis("off")

axes[1].imshow(log_vis_centered, cmap='gray')
axes[1].set_title("LoG Response (Zero at Gray 128)", fontsize=12)
axes[1].axis("off")

axes[2].imshow(log_vis_abs, cmap='gray')
axes[2].set_title("LoG Absolute Response (|Laplacian f|)", fontsize=12)
axes[2].axis("off")

plt.tight_layout()
fig_save_path = os.path.join(output_dir, "log_convolution_result.png")
plt.savefig(fig_save_path, dpi=300)


# =========================================================================
# QUESTION 4(b): Sobel and Prewitt Operators
# ========================================================================= 

# Sobel: (c=2)
sobel_x = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]])
sobel_y = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]])

sobel_x_res = cv2.filter2D(gray_img.astype(np.float64), -1, sobel_x)
sobel_y_res = cv2.filter2D(gray_img.astype(np.float64), -1, sobel_y)

gradient_magnitude_sobel = np.sqrt(sobel_x_res**2 + sobel_y_res**2)

print("Sobel:", gradient_magnitude_sobel.max(), gradient_magnitude_sobel.min(), gradient_magnitude_sobel.mean())

# Determine cutoff value: 
sobel_cutoffs = [20, 50, 100, 200]

for cutoff in sobel_cutoffs:
    edge_map = (gradient_magnitude_sobel > cutoff).astype(np.uint8) * 255
    cv2.imwrite(os.path.join(output_dir, "sobel_edge_map_{}.png".format(cutoff)), edge_map)

# Prewitt: (c=1)
prewitt_x = np.array([[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]])
prewitt_y = np.array([[-1, -1, -1], [0, 0, 0], [1, 1, 1]])

prewitt_x_res = cv2.filter2D(gray_img.astype(np.float64), -1, prewitt_x)
prewitt_y_res = cv2.filter2D(gray_img.astype(np.float64), -1, prewitt_y)

gradient_magnitude_prewitt = np.sqrt(prewitt_x_res**2 + prewitt_y_res**2)

print("Prewitt:", gradient_magnitude_prewitt.max(), gradient_magnitude_prewitt.min(), gradient_magnitude_prewitt.mean())

prewitt_cutoffs = [15, 50, 100, 150]

for cutoff in prewitt_cutoffs:
    edge_map = (gradient_magnitude_prewitt > cutoff).astype(np.uint8) * 255
    cv2.imwrite(os.path.join(output_dir, "prewitt_edge_map_{}.png".format(cutoff)), edge_map)

# Display and save comparison figure for Question 4(b)
fig, axes = plt.subplots(2, 4, figsize=(16, 8))

for idx, c in enumerate(sobel_cutoffs):
    edge = (gradient_magnitude_sobel > c).astype(np.uint8) * 255
    axes[0, idx].imshow(edge, cmap='gray')
    axes[0, idx].set_title(f"Sobel (Cutoff = {c})", fontsize=12)
    axes[0, idx].axis('off')

for idx, c in enumerate(prewitt_cutoffs):
    edge = (gradient_magnitude_prewitt > c).astype(np.uint8) * 255
    axes[1, idx].imshow(edge, cmap='gray')
    axes[1, idx].set_title(f"Prewitt (Cutoff = {c})", fontsize=12)
    axes[1, idx].axis('off')

plt.tight_layout()
fig_4b_save_path = os.path.join(output_dir, "edge_maps_comparison.png")
plt.savefig(fig_4b_save_path, dpi=300)
print(f"Question 4(b) comparison figure saved to: {fig_4b_save_path}")

# =========================================================================
# QUESTION 4(c): K-Means Clustering
# ========================================================================= 

img_rgb = cv2.cvtColor(img_color, cv2.COLOR_BGR2RGB)
# Reshape the color image into N x 3 matrix of pixels [R, G, B]
pixels = img_rgb.reshape(-1, 3).astype(np.float32)

# K-Means
K = [2, 3, 4, 5]

criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 0.2) # Stopping criteria: 100 iterations or epsilon = 0.2

for k in K:
    _, labels, centers = cv2.kmeans(pixels, k, None, criteria, 10, cv2.KMEANS_RANDOM_CENTERS)

    # Convert centers to int (RGB values)
    centers = np.uint8(centers)
    print(f"For {k} clusters, centers are: {centers}")
    # Reconstruct the segmented image: replace the pixel with its cluster centers
    segmented_image = centers[labels.flatten()].reshape(img_rgb.shape)
    # print("labels.flatten().shape: ", labels.flatten().shape)
    # print("centers.shape: ", centers.shape)
    # print("centers[labels.flatten()].shape: ", centers[labels.flatten()].shape)
    cv2.imwrite(os.path.join(output_dir, "kmeans_segmented_{}.png".format(k)), segmented_image)

# Display and save comparison figure for Question 4(c)
fig, axes = plt.subplots(1, 4, figsize=(20, 5))
K_vis = [2, 3, 4, 5]
for idx, k in enumerate(K_vis):
    img = cv2.imread(os.path.join(output_dir, f"kmeans_segmented_{k}.png"))
    axes[idx].imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    axes[idx].set_title(f"K-Means ({k} clusters)", fontsize=12)
    axes[idx].axis('off')

plt.tight_layout()
fig_4c_save_path = os.path.join(output_dir, "kmeans_segmentation_comparison.png")
plt.savefig(fig_4c_save_path, dpi=300) 

# =========================================================================
# QUESTION 4(d): Otsu's Method
# ========================================================================= 

for levels in [2, 3, 4, 5]:
    thresholds = threshold_multiotsu(gray_img, classes=levels)
    print(f"Otsu threshold ({levels} levels): {thresholds}")
    
    # assign pixels to classes
    indices = np.digitize(gray_img, bins=thresholds)
    level_values = np.linspace(0, 255, levels).astype(np.uint8)
    segmented_image = level_values[indices]
    cv2.imwrite(os.path.join(output_dir, "otsu_segmented_{}.png".format(levels)), segmented_image)