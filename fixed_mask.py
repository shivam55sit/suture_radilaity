import cv2
import numpy as np
from skimage.morphology import skeletonize
import math

# --------------------------------------------------------
# UTILITY: FIND ENDPOINTS IN SKELETON (pixel with 1 neighbor)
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
# UTILITY: COMPUTE ANGLE OF SUTURE RELATIVE TO CENTER
# --------------------------------------------------------
def compute_angle(center, pt):
    dx = pt[0] - center[0]
    dy = center[1] - pt[1]  # invert Y axis (image coordinates)
    angle = math.degrees(math.atan2(dy, dx))
    if angle < 0:
        angle += 360
    return angle


# --------------------------------------------------------
# MAIN FUNCTION: FIX + COUNT + ANGLE DETECTION
# --------------------------------------------------------
def fix_and_count_sutures(mask_path, output_mask_path, output_vis_path):

    # ----------------------------
    # LOAD BINARY SUTURE MASK
    # ----------------------------
    img = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError("Cannot load input suture mask.")

    bin_mask = (img > 127).astype(np.uint8)

    # ----------------------------
    # STEP 1 – Close small gaps
    # ----------------------------
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    closed = cv2.morphologyEx(bin_mask, cv2.MORPH_CLOSE, kernel)

    # ----------------------------
    # STEP 2 – Remove tiny noise blobs
    # ----------------------------
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(closed)
    cleaned = np.zeros_like(closed)

    for i in range(1, num_labels):
        if stats[i, cv2.CC_STAT_AREA] > 20:
            cleaned[labels == i] = 1

    # ----------------------------
    # STEP 3 – Skeletonization
    # ----------------------------
    skeleton = skeletonize(cleaned).astype(np.uint8)

    # ----------------------------
    # STEP 4 – Connect broken sutures using endpoints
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

            # connect if endpoints are moderately close
            if 3 < dist < 40:
                cv2.line(final_mask, p1, p2, 1, 1)
                used.add(i)
                used.add(j)
                break

    # final dilation (optional)
    final_mask = cv2.dilate(final_mask, np.ones((2, 2), np.uint8))

    # ----------------------------------------------------
    # STEP 5 — FIND FINAL SUTURE COUNT AS CONNECTED LINES
    # ----------------------------------------------------
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(final_mask)

    suture_angles = []
    H, W = final_mask.shape
    center = (W // 2, H // 2)

    # Visualization image
    vis = cv2.cvtColor(final_mask * 255, cv2.COLOR_GRAY2BGR)

    suture_count = 0

    for i in range(1, num_labels):
        area = stats[i, cv2.CC_STAT_AREA]
        if area < 30:
            continue  # skip tiny blobs

        suture_count += 1

        # Get centroid of the suture
        cx, cy = centroids[i]

        # Compute angle
        angle = compute_angle(center, (cx, cy))
        suture_angles.append(angle)

        # Draw angle and centroid on visualization
        cv2.circle(vis, (int(cx), int(cy)), 4, (0, 0, 255), -1)
        cv2.putText(vis, f"{angle:.1f}°", (int(cx) + 5, int(cy) - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

    # ----------------------------
    # SAVE CLEANED MASK & VISUAL
    # ----------------------------
    cv2.imwrite(output_mask_path, (final_mask * 255).astype(np.uint8))
    cv2.imwrite(output_vis_path, vis)

    print("\n==============================")
    print("  SUTURE PROCESSING COMPLETE")
    print("==============================")
    print(f"Total Sutures Detected: {suture_count}")
    print("Angles:", [round(a, 1) for a in suture_angles])
    print(f"\n✔ Clean mask saved at: {output_mask_path}")
    print(f"✔ Visualization saved at: {output_vis_path}")
    print("==============================")

    return suture_count, suture_angles


# --------------------------------------------------------
# RUN DIRECTLY
# --------------------------------------------------------
if __name__ == "__main__":

    input_mask = r"single_output\1313804_0.400731001670905505_suture_mask.png"          # ← change input
    output_mask = "fixed_suture_mask.png"   # output mask
    output_vis = "suture_angles_visual.png" # visualization with labels

    fix_and_count_sutures(input_mask, output_mask, output_vis)
