import os
import cv2
import numpy as np
import torch
import albumentations as A
from albumentations.pytorch import ToTensorV2
import segmentation_models_pytorch as smp

# ==========================================
# CONFIG
# ==========================================
IMG_SIZE = (512, 512)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
ENCODER_NAME = "timm-efficientnet-b0"

MODEL_CONFIGS = {
    "suture": {
        "MODEL_PATH": r"best_suture_model_final_poc.pth",
        "COLOR": (0, 0, 255),   # Red
        "THRESH": 0.30,
    },
    "limbus": {
        "MODEL_PATH": r"best_limbus_model_final_poc.pth",
        "COLOR": (255, 255, 0),  # Yellow
        "THRESH": 0.50,
    }
}

# ==========================================
# TRANSFORM
# ==========================================
def get_test_transforms():
    return A.Compose([
        A.Resize(IMG_SIZE[0], IMG_SIZE[1]),
        A.CLAHE(p=1.0, clip_limit=2.0, tile_grid_size=(8, 8)),
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ToTensorV2()
    ])

# ==========================================
# MODEL LOADER
# ==========================================
def load_model(model_path):
    model = smp.UnetPlusPlus(
        encoder_name=ENCODER_NAME,
        encoder_weights=None,
        in_channels=3,
        classes=1,
    )
    model.load_state_dict(torch.load(model_path, map_location=DEVICE))
    model.to(DEVICE)
    model.eval()
    return model

# ==========================================
# PREDICT SINGLE MASK
# ==========================================
def predict_mask(model, image_tensor, threshold):
    with torch.no_grad():
        output = model(image_tensor.unsqueeze(0).to(DEVICE))
        prob = torch.sigmoid(output).cpu().numpy()[0, 0]
        mask = (prob > threshold).astype(np.uint8)
    return mask  # 512×512 binary mask

# ------------------------------------------
# LIMBUS CONTOUR DRAWING
# ------------------------------------------
def create_contour(mask_2d, color, thickness=3):
    mask_8 = (mask_2d * 255).astype(np.uint8)
    contours, _ = cv2.findContours(mask_8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    overlay = np.zeros((mask_2d.shape[0], mask_2d.shape[1], 3), dtype=np.uint8)
    cv2.drawContours(overlay, contours, -1, color, thickness)
    return overlay

# ==========================================
# MAIN SINGLE IMAGE PIPELINE
# ==========================================
def process_single_image(image_path, output_dir="single_output"):

    os.makedirs(output_dir, exist_ok=True)
    file_name = os.path.splitext(os.path.basename(image_path))[0]

    # Load original
    orig = cv2.imread(image_path)
    if orig is None:
        raise ValueError("Error loading input image.")

    orig_h, orig_w = orig.shape[:2]

    # Prepare input
    img_rgb = cv2.cvtColor(orig, cv2.COLOR_BGR2RGB)
    transforms = get_test_transforms()
    aug = transforms(image=img_rgb)
    img_tensor = aug["image"]

    # Load models
    print("Loading models...")
    suture_model = load_model(MODEL_CONFIGS["suture"]["MODEL_PATH"])
    limbus_model = load_model(MODEL_CONFIGS["limbus"]["MODEL_PATH"])

    # Predict masks
    print("Predicting masks...")
    suture_mask_512 = predict_mask(suture_model, img_tensor, MODEL_CONFIGS["suture"]["THRESH"])
    limbus_mask_512 = predict_mask(limbus_model, img_tensor, MODEL_CONFIGS["limbus"]["THRESH"])

    # Resize masks to original size
    suture_mask_full = cv2.resize(suture_mask_512 * 255, (orig_w, orig_h), interpolation=cv2.INTER_NEAREST)
    limbus_mask_full = cv2.resize(limbus_mask_512 * 255, (orig_w, orig_h), interpolation=cv2.INTER_NEAREST)

    # Save pure masks
    cv2.imwrite(os.path.join(output_dir, f"{file_name}_suture_mask.png"), suture_mask_full)
    cv2.imwrite(os.path.join(output_dir, f"{file_name}_limbus_mask.png"), limbus_mask_full)

    # Combined color mask only (no overlay)
    combined_mask = np.zeros_like(orig)
    combined_mask[suture_mask_full == 255] = MODEL_CONFIGS["suture"]["COLOR"]
    combined_mask[limbus_mask_full == 255] = MODEL_CONFIGS["limbus"]["COLOR"]

    cv2.imwrite(os.path.join(output_dir, f"{file_name}_combined_mask.png"), combined_mask)

    # OPTIONAL: Visual contour overlay (old output style)
    contour_overlay = np.zeros((IMG_SIZE[0], IMG_SIZE[1], 3), dtype=np.uint8)
    contour_overlay[suture_mask_512 == 1] = MODEL_CONFIGS["suture"]["COLOR"]

    limbus_contour = create_contour(limbus_mask_512, MODEL_CONFIGS["limbus"]["COLOR"])
    contour_overlay[limbus_contour.sum(axis=2) > 0] = limbus_contour[limbus_contour.sum(axis=2) > 0]

    overlay_resized = cv2.resize(contour_overlay, (orig_w, orig_h), interpolation=cv2.INTER_NEAREST)
    blended = cv2.addWeighted(orig, 0.7, overlay_resized, 0.3, 0)

    cv2.imwrite(os.path.join(output_dir, f"{file_name}_combined_contour.png"), blended)

    print("\n✅ Saved:")
    print(f"  {file_name}_suture_mask.png")
    print(f"  {file_name}_limbus_mask.png")
    print(f"  {file_name}_combined_mask.png")
    print(f"  {file_name}_combined_contour.png")

# ==========================================
# EXECUTION
# ==========================================
if __name__ == "__main__":

    input_image = r"C:\Users\shivam.prajapati\Documents\lvp-projects\KPOP_suture\P1468322\1313804_0.400731001670905505.jpg"  #<---- change this
    process_single_image(input_image)
