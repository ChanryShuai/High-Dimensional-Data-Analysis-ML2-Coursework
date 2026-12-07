import numpy as np
import matplotlib.pyplot as plt  
import cv2
import os

def my_imfilter(image, kernel):
    """transforms an image by replacing each pixel with a weighted combination of its neighbors"""
    
    kh, kw = kernel.shape

    # evaluate kernel shape
    if kh%2 == 0 or kw%2 == 0:
        raise ValueError("Kernel shape must be odd")

    # handle 2D grayscale images
    squeeze = False
    if image.ndim == 2:
        image = image[:, :, np.newaxis]
        squeeze = True

    image_shape = image.shape

    # pad input image with 0s
    pad_h = (kh-1)//2
    pad_w = (kw-1)//2
    padded_matrix = np.pad(image, pad_width=((pad_h, pad_h), (pad_w, pad_w), (0,0)), mode='constant', constant_values=0)
    output = np.zeros(image.shape, dtype=np.float64)

    # convolve each channel
    h, w, channels = image_shape
    for c in range(channels):
        for i in range(h):
            for j in range(w):
                output[i, j, c] = np.sum(padded_matrix[i:i+kh, j:j+kw, c] * kernel)
    
    return output.squeeze() if squeeze else output

def _grayscale(image):
    """ convert BGR image to grayscale. Perceptual (ITU-R BT.601)"""
    return image[:,:,0] * 0.114 + image[:,:,1] * 0.587 + image[:,:,2] * 0.299

def J1_noise(grayscale_image, variance):
    """ add gaussian noise to a grayscale image """
    image_normalized = grayscale_image / 255.0

    # generate gaussian noise
    noise = np.random.normal(0, np.sqrt(variance), image_normalized.shape)
    noisy_image = (np.clip(image_normalized + noise, 0, 1)*255).astype(np.uint8)

    MSE = np.mean((noisy_image-grayscale_image)**2)
    PSNR = 10 * np.log10(255**2/MSE)

    return noisy_image, PSNR

def J2_noise(grayscale_image, probability):
    image = grayscale_image.copy()
    total_pixel = image.shape[0]*image.shape[1]
    num_noisy_pixels = int(total_pixel * probability)
    
    # generate random indices 
    noise_indices = np.random.choice(total_pixel, num_noisy_pixels, replace=False)
    
    # split to salt and pepper
    half_split = num_noisy_pixels // 2
    salt_indices = noise_indices[:half_split]
    pepper_indices = noise_indices[half_split:]

    # set pixels to [0, 255] to salt and pepper pixels
    image[np.unravel_index(pepper_indices, image.shape)] = 0
    image[np.unravel_index(salt_indices, image.shape)] = 255
    
    MSE = np.mean((image-grayscale_image)**2)
    PSNR = 10 * np.log10(255**2/MSE)

    return image, PSNR
    
def am_kernel(size):
    return np.ones((size, size))/(size*size)
    
def gaussian_kernel(sigma, size):
    radius = size // 2
    y, x = np.ogrid[-radius:radius+1, -radius:radius+1]

    kernel = np.exp(-(x**2 + y**2) / (2 * sigma**2))
    normalized_kernel = kernel / np.sum(kernel)

    return normalized_kernel

def median_min_max_filter(grayscale_image, filter_type, size):
    
    pad = size // 2
    padded_image = np.pad(grayscale_image, pad_width=((pad, pad), (pad, pad)), mode='constant', constant_values=0)
    h, w = grayscale_image.shape
    output_image = np.zeros_like(grayscale_image)

    for i in range(h):
        for j in range(w):
            neighborhood = padded_image[i:i+size, j:j+size]
            sorted_vals = np.sort(neighborhood.flatten())
            if filter_type == "median":
                output_image[i,j] = sorted_vals[len(sorted_vals)//2]
            elif filter_type == "minimum":
                output_image[i,j] = sorted_vals[0]
            elif filter_type == "maximum":
                output_image[i,j] = sorted_vals[-1]
    
    return output_image


def main():
    image_path = "../Flower.jpg"
    image_array = cv2.imread(image_path)
    grayscale_image = _grayscale(image_array)

    J1, PSNR1 = J1_noise(grayscale_image, 0.01)
    J2, PSNR2 = J2_noise(grayscale_image, 0.05)
    print("="*50)
    print("PSNR after adding noise:", PSNR1, PSNR2)
    cv2.imwrite("J1.png", J1)
    cv2.imwrite("J2.png", J2)

    print("="*50)
    am_k = am_kernel(3)
    J1_am = my_imfilter(J1, am_k)
    J2_am = my_imfilter(J2, am_k)
    gauss_k = gaussian_kernel(1, 3)
    J1_gauss = my_imfilter(J1, gauss_k)
    J2_gauss = my_imfilter(J2, gauss_k)

    J1_am_PSNR = 10 * np.log10(255**2 / np.mean((J1_am - grayscale_image)**2))
    J2_am_PSNR = 10 * np.log10(255**2 / np.mean((J2_am - grayscale_image)**2))
    J1_g_PSNR = 10 * np.log10(255**2 / np.mean((J1_gauss - grayscale_image)**2))
    J2_g_PSNR = 10 * np.log10(255**2 / np.mean((J2_gauss - grayscale_image)**2))
        
    print("PSNR after arithmetic mean filter:", J1_am_PSNR, J2_am_PSNR)
    print("PSNR after Gaussian filter:", J1_g_PSNR, J2_g_PSNR)
    cv2.imwrite("J1_am.png", J1_am)
    cv2.imwrite("J2_am.png", J2_am)
    cv2.imwrite("J1_gaussian.png", J1_gauss)
    cv2.imwrite("J2_gaussian.png", J2_gauss)

    for filter_type in ["median", "minimum", "maximum"]:
        filtered_image_j1 = median_min_max_filter(J1, filter_type, 3)
        psnr_j1 = 10 * np.log10(255**2 / np.mean((filtered_image_j1 - grayscale_image)**2))
        cv2.imwrite(f"J1_{filter_type}_filter.png", filtered_image_j1)
        print(f"{filter_type} on J1: PSNR = {psnr_j1}")
        filtered_image_j2 = median_min_max_filter(J2, filter_type, 3)
        psnr_j2 = 10 * np.log10(255**2 / np.mean((filtered_image_j2 - grayscale_image)**2))
        cv2.imwrite(f"J2_{filter_type}_filter.png", filtered_image_j2)
        print(f"{filter_type} on J2: PSNR = {psnr_j2}")

if __name__ == "__main__":
    main()