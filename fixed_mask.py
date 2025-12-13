import cv2
import numpy as np
from skimage.morphology import skeletonize
import math

# --------------------------------------------------------
# FIND ENDPOINTS IN SKELETON (pixel with exactly 1 neighbor)
# --------------------------------------------------------
def find_endpoints(skel):
    endpoints = []
    H, W = skel.shape

    for y in range(1, H - 1):
        for x in range(1, W - 1):
            if skel[y, x] == 1:
                neighbors = np.sum(skel[y-1:y+2, x-1:x+2]) - 1
                if neighbors == 1:
                    endpoints.append((x, y))
    return endpoints


# --------------------------------------------------------
# REMOVE SHORT / NOISY SKELETON COMPONENTS
# --------------------------------------------------------
def remove_short_skeletons(skeleton, min_length=45):
    """
    Removes skeleton components shorter than min_length pixels
    """
    num_labels, labels = cv2.connectedComponents(skeleton)
    cleaned = np.zeros_like(skeleton)

    for i in range(1, num_labels):
        component = (labels == i).astype(np.uint8)
        length = np.sum(component)

        if length >= min_length:
            cleaned[component == 1] = 1

    return cleaned


# --------------------------------------------------------
# COMPUTE ANGLE RELATIVE TO CENTER
# --------------------------------------------------------
def compute_angle(center, pt):
    dx = pt[0] - center[0]
    dy = center[1] - pt[1]  # invert Y-axis for image coords
    angle = math.degrees(math.atan2(dy, dx))
    return angle + 360 if angle < 0 else angle


# --------------------------------------------------------
# MAIN FUNCTION
# --------------------------------------------------------
def fix_and_count_sutures(mask_path, output_mask_path, output_vis_path):

    # ----------------------------
    # LOAD BINARY MASK
    # ----------------------------
    img = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError("Cannot load input suture mask.")

    bin_mask = (img > 127).astype(np.uint8)

    # ----------------------------
    # STEP 1 – CLOSE SMALL GAPS
    # ----------------------------
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    closed = cv2.morphologyEx(bin_mask, cv2.MORPH_CLOSE, kernel)

    # ----------------------------
    # STEP 2 – REMOVE SMALL BLOBS
    # ----------------------------
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(closed)
    cleaned = np.zeros_like(closed)

    for i in range(1, num_labels):
        if stats[i, cv2.CC_STAT_AREA] > 25:
            cleaned[labels == i] = 1

    # ----------------------------
    # STEP 3 – SKELETONIZATION
    # ----------------------------
    skeleton = skeletonize(cleaned).astype(np.uint8)

    # ----------------------------
    # STEP 4 – REMOVE SHORT NOISY SUTURES
    # 🔥 THIS FIXES YOUR ISSUE
    # ----------------------------
    skeleton = remove_short_skeletons(
        skeleton,
        min_length=60  # tune: 35–60 depending on image scale
    )

    # ----------------------------
    # STEP 5 – CONNECT BROKEN ENDPOINTS
    # ----------------------------
    endpoints = find_endpoints(skeleton)
    final_mask = skeleton.copy()
    used = set()

    for i, p1 in enumerate(endpoints):
        if i in used:
            continue

        for j, p2 in enumerate(endpoints):
            if j <= i or j in used:
                continue

            dist = np.linalg.norm(np.array(p1) - np.array(p2))

            if 5 < dist < 40:
                cv2.line(final_mask, p1, p2, 1, 1)
                used.add(i)
                used.add(j)
                break

    # ----------------------------
    # FINAL THIN DILATION
    # ----------------------------
    final_mask = cv2.dilate(final_mask, np.ones((2, 2), np.uint8))

    # ----------------------------
    # STEP 6 – COUNT & ANGLES
    # ----------------------------
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(final_mask)

    H, W = final_mask.shape
    center = (W // 2, H // 2)

    vis = cv2.cvtColor(final_mask * 255, cv2.COLOR_GRAY2BGR)

    suture_angles = []
    suture_count = 0

    for i in range(1, num_labels):
        area = stats[i, cv2.CC_STAT_AREA]
        if area < 50:
            continue

        suture_count += 1

        cx, cy = centroids[i]
        angle = compute_angle(center, (cx, cy))
        suture_angles.append(angle)

        cv2.circle(vis, (int(cx), int(cy)), 4, (0, 0, 255), -1)
        cv2.putText(
            vis,
            f"{angle:.1f}°",
            (int(cx) + 6, int(cy) - 6),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 0),
            1
        )

    # ----------------------------
    # SAVE OUTPUTS
    # ----------------------------
    cv2.imwrite(output_mask_path, (final_mask * 255).astype(np.uint8))
    cv2.imwrite(output_vis_path, vis)

    print("\n==============================")
    print("  SUTURE PROCESSING COMPLETE")
    print("==============================")
    print(f"Total Sutures Detected: {suture_count}")
    print("Angles (deg):", [round(a, 1) for a in suture_angles])
    print(f"✔ Clean mask saved: {output_mask_path}")
    print(f"✔ Visualization saved: {output_vis_path}")
    print("==============================")

    return suture_count, suture_angles


# --------------------------------------------------------
# RUN DIRECTLY
# --------------------------------------------------------
if __name__ == "__main__":

    input_mask = r"single_output\BEL-PN37961_Abdul Raheman__Imaging_20_9_23 9_57 AM_003_suture_mask.png"
    output_mask = "fixed_suture_mask.png"
    output_vis = "suture_angles_visual.png"

    fix_and_count_sutures(input_mask, output_mask, output_vis)
