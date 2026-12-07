import numpy as np
import matplotlib.pyplot as plt 
import cv2

image_path = "../Flower.jpg"

# read original
image_array = cv2.imread(image_path)
print("image shape: ", image_array.shape)

# a). resize it to 1/3
resized_img = cv2.resize(image_array, (int(image_array.shape[1]/3), int(image_array.shape[0]/3)))
print("resized image shape: ", resized_img.shape)
cv2.imwrite('resized_image.jpg', resized_img)

#b). convert to gray 
gray_img = cv2.cvtColor(image_array, cv2.COLOR_BGR2GRAY)
cv2.imwrite('grayscale_img.jpg', gray_img)   
print("gray image shape:", gray_img.shape)

# convert to black and white
bw_level = 0.45
threshold_value = int(255 * bw_level)
_, BW_img = cv2.threshold(gray_img, threshold_value, 255, cv2.THRESH_BINARY)
cv2.imwrite('bw_img.jpg', BW_img)

#c). Histogram of the gray image
plt.hist(gray_img.ravel(), bins=256, range=(0, 256))
plt.title("Histogram of the gray image")
plt.xlabel("Pixel Intensity")
plt.ylabel("Frequency")
plt.savefig("histogram.png")

# contrast of the image
contrast = int(np.max(gray_img)) - int(np.min(gray_img))
print("contrast: ", contrast)

# d). Transformations

# Linear transformation
a = 1.4
b = -20
linear_transformed_img = np.clip(a * gray_img + b, 0, 255).astype(np.uint8)
cv2.imwrite('linear_transformed_img.jpg', linear_transformed_img)
plt.hist(linear_transformed_img.ravel(), bins=256, range=(0, 256))
plt.title("Histogram of linear transformation")
plt.xlabel("Pixel Intensity")
plt.ylabel("Frequency")
plt.savefig("histogram_linear.png")

# Log transformation
c = 40
log_transformed_img = np.clip(c * np.log(1 + gray_img), 0, 255).astype(np.uint8)
cv2.imwrite('log_transformed_img.jpg', log_transformed_img)
plt.hist(log_transformed_img.ravel(), bins=256, range=(0, 256))
plt.title("Histogram of log transformation")
plt.xlabel("Pixel Intensity")
plt.ylabel("Frequency")
plt.savefig("histogram_log.png")

# Power-law transformation
c_power = 0.1
gamma = 1.4
power_law_img = np.clip(c_power * gray_img**gamma, 0, 255).astype(np.uint8)
cv2.imwrite('power_law_img.jpg', power_law_img)
plt.hist(power_law_img.ravel(), bins=256, range=(0, 256))
plt.title("Histogram of power-law transformation")
plt.xlabel("Pixel Intensity")
plt.ylabel("Frequency")
plt.savefig("histogram_power_law.png")

# thresholding at 120
_, threshold_img = cv2.threshold(gray_img, 120, 255, cv2.THRESH_BINARY)
cv2.imwrite('threshold_120_img.jpg', threshold_img)
plt.hist(threshold_img.ravel(), bins=256, range=(0, 256))
plt.title("Histogram of thresholding at 120")
plt.xlabel("Pixel Intensity")
plt.ylabel("Frequency")
plt.savefig("histogram_threshold_120.png")

# histogram shift: [25, 225], then +50
shifted_img = np.clip(gray_img+50, 25, 225).astype(np.uint8)
cv2.imwrite('histogram_shift_img.jpg', shifted_img)
plt.hist(shifted_img.ravel(), bins=256, range=(0, 256))
plt.title("Histogram of histogram shift")
plt.xlabel("Pixel Intensity")
plt.ylabel("Frequency")
plt.savefig("histogram_shift.png")

# histogram stretch: lambda = 235
lambda_stretch = 235
stretch_img = np.clip((gray_img-np.min(gray_img)/(np.max(gray_img)-np.min(gray_img)))*lambda_stretch, 0, 255).astype(np.uint8)
cv2.imwrite('histogram_stretch_img.jpg', stretch_img)
plt.hist(stretch_img.ravel(), bins=256, range=(0, 256))
plt.title("Histogram of histogram stretch")
plt.xlabel("Pixel Intensity")
plt.ylabel("Frequency")
plt.savefig("histogram_stretch.png")

transformations = [
    ("Linear Transformation", linear_transformed_img),
    ("Log Transformation", log_transformed_img),
    ("Power-Law Transformation", power_law_img),
    ("Thresholding at 120", threshold_img),
    ("Histogram Shift", shifted_img),
    ("Histogram Stretch", stretch_img),
]

fig, axes = plt.subplots(6, 2, figsize=(10, 20))

for i, (title, img) in enumerate(transformations):
    ax_img, ax_hist = axes[i]
    ax_img.imshow(img, cmap="gray")
    ax_img.set_title(title)
    ax_img.axis("off")
    ax_hist.hist(img.ravel(), bins=256, range=(0, 256))
    ax_hist.set_title(title)
    ax_hist.set_xlabel("Pixel Intensity")
    ax_hist.set_ylabel("Frequency")

plt.tight_layout()
plt.savefig("transformations.png")
plt.show()