
import cv2
import numpy as np
from PIL import Image
from scipy.stats import skew
from skimage.feature import (
    hog,
    local_binary_pattern,
    graycomatrix,
    graycoprops
)


def extract_hsv_features(image_path):
    image = cv2.imread(image_path)

    if image is None:
        return None

    image = cv2.resize(image, (224, 224))
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    features = []

    # Histogram for Hue, Saturation, and Value
    for channel in range(3):
        hist = cv2.calcHist(
            [hsv],
            [channel],
            None,
            [32],
            [0, 256]
        )
        hist = cv2.normalize(hist, hist).flatten()
        features.extend(hist)

    return features

def extract_color_moments(image_path):
    image = Image.open(image_path).convert("RGB")
    image = image.resize((224, 224))

    img = np.asarray(image, dtype=np.float32) / 255.0

    features = []

    for channel in range(3):
        pixels = img[:, :, channel].flatten()

        features.extend([
            np.mean(pixels),
            np.std(pixels),
            skew(pixels)
        ])

    return features

def extract_lbp_features(image_path):
    image = Image.open(image_path).convert("L")
    image = image.resize((224, 224))

    gray = np.asarray(image)

    radius = 2
    points = 8 * radius

    lbp = local_binary_pattern(
        gray,
        points,
        radius,
        method="uniform"
    )

    hist, _ = np.histogram(
        lbp.ravel(),
        bins=np.arange(0, points + 3),
        range=(0, points + 2)
    )

    hist = hist.astype("float32")
    hist /= (hist.sum() + 1e-7)

    return hist

def extract_glcm_features(image_path):
    image = Image.open(image_path).convert("L")
    image = image.resize((224, 224))

    gray = np.asarray(image)

    # Reduce image to 8 gray levels
    gray = (gray / 32).astype(np.uint8)

    glcm = graycomatrix(
        gray,
        distances=[1, 3],
        angles=[0, np.pi/4],
        levels=8,
        symmetric=True,
        normed=True
    )

    features = []

    properties = [
        "contrast",
        "homogeneity",
        "energy",
        "correlation"
    ]

    for prop in properties:
        values = graycoprops(glcm, prop)
        features.extend(values.flatten())

    return features

def extract_hog_features(image_path):
    image = Image.open(image_path).convert("L")
    image = image.resize((128, 128))

    gray = np.asarray(image)

    features = hog(
        gray,
        orientations=9,
        pixels_per_cell=(16, 16),
        cells_per_block=(2, 2),
        block_norm="L2-Hys",
        feature_vector=True
    )

    return features

def extract_center_background_features(image_path):
    image = Image.open(image_path).convert("RGB")
    image = image.resize((224, 224))

    img = np.asarray(image, dtype=np.float32) / 255.0

    # Central region
    center = img[56:168, 56:168, :]

    # Background: four corner regions
    corners = np.concatenate([
        img[:56, :56, :].reshape(-1, 3),
        img[:56, -56:, :].reshape(-1, 3),
        img[-56:, :56, :].reshape(-1, 3),
        img[-56:, -56:, :].reshape(-1, 3)
    ])

    center_mean = center.mean(axis=(0, 1))
    background_mean = corners.mean(axis=0)

    difference = np.abs(center_mean - background_mean)

    return np.concatenate([
        center_mean,
        background_mean,
        difference
    ])


def extract_features(image_path):
    image_path = str(image_path)

    features = np.concatenate([
        extract_hsv_features(image_path),
        extract_color_moments(image_path),
        extract_lbp_features(image_path),
        extract_glcm_features(image_path),
        extract_hog_features(image_path),
        extract_center_background_features(image_path)
    ])

    if features.shape != (1912,):
        raise ValueError("Incorrect feature count")

    return features
