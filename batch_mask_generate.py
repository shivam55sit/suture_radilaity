import os
import cv2
import numpy as np
import torch
import albumentations as A
from albumentations.pytorch import ToTensorV2
import segmentation_models_pytorch as smp
from torch.utils.data import Dataset, DataLoader
import glob
from typing import Tuple, List, Any

# ==========================================
# 1. CONFIGURATION 
# ==========================================
COMMON_CONFIG = {
    "IMG_SIZE": (512, 512),
    "DEVICE": "cuda" if torch.cuda.is_available() else "cpu",
    "ENCODER_NAME": "timm-efficientnet-b0",
    "BATCH_SIZE": 4, 
}

MODEL_CONFIGS = {
    "suture": {
        "MODEL_PATH": r"best_suture_model_final_poc.pth",
        "COLOR": (0, 0, 255),  # Red (BGR)
        "PREDICTION_THRESHOLD": 0.3,
    },
    "limbus": {
        "MODEL_PATH": r"best_limbus_model_final_poc.pth",
        "COLOR": (255, 255, 0),  # Yellow (BGR)
        "PREDICTION_THRESHOLD": 0.5,
    }
}

TEST_IMAGE_FOLDER = r"P1468322"
OUTPUT_FOLDER = "combined_predictions_batch"

# -------------------------------------------------
# 2. DATASET
# -------------------------------------------------
class TestImageDataset(Dataset):
    def __init__(self, image_paths: List[str], transform=None):
        self.image_paths = image_paths
        self.transform = transform

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        image = cv2.imread(img_path)
        
        if image is None:
            raise RuntimeError(f"Failed to load image at {img_path}")
             
        original_image = image.copy()
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        filename = os.path.basename(img_path)
        
        if self.transform:
            augmented = self.transform(image=image_rgb)
            image_tensor = augmented['image']
        else:
            image_tensor = ToTensorV2()(image=image_rgb)['image']
            
        return image_tensor, original_image, filename

# -------------------------------------------------
# 3. CUSTOM COLLATE FUNCTION
# -------------------------------------------------
def custom_collate_fn(batch):
    image_tensors = [item[0] for item in batch]
    original_images = [item[1] for item in batch]
    filenames = [item[2] for item in batch]
    return torch.stack(image_tensors, 0), original_images, filenames

# -------------------------------------------------
# 4. TRANSFORMS
# -------------------------------------------------
def get_test_transforms():
    return A.Compose([
        A.Resize(COMMON_CONFIG['IMG_SIZE'][0], COMMON_CONFIG['IMG_SIZE'][1]),
        A.CLAHE(p=1.0, clip_limit=2.0, tile_grid_size=(8, 8)),
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ToTensorV2()
    ])

# -------------------------------------------------
# 5. MODEL LOADING
# -------------------------------------------------
def load_model(model_name: str):
    config = MODEL_CONFIGS[model_name]
    try:
        model = smp.UnetPlusPlus(
            encoder_name=COMMON_CONFIG['ENCODER_NAME'], 
            encoder_weights=None,
            in_channels=3, 
            classes=1,
        )
        model.load_state_dict(torch.load(config['MODEL_PATH'], map_location=COMMON_CONFIG['DEVICE']))
        model.to(COMMON_CONFIG['DEVICE'])
        model.eval()
        return model
    except FileNotFoundError:
        print(f"Error: Model file '{config['MODEL_PATH']}' for {model_name} not found.")
        return None

def predict_batch(model, image_tensors, threshold):
    if model is None:
        B, C, H, W = image_tensors.shape
        return np.zeros((B, H, W), dtype=np.uint8)

    with torch.no_grad():
        outputs = model(image_tensors)

    probabilities = torch.sigmoid(outputs).cpu().numpy()
    prediction_mask = (probabilities.squeeze(1) > threshold).astype(np.uint8)
    return prediction_mask

# -------------------------------------------------
# 6. LIMBUS CONTOUR UTILITY
# -------------------------------------------------
def create_contour_overlay(mask_2d, color, thickness=4):
    mask_8bit = (mask_2d * 255).astype(np.uint8)
    contours, _ = cv2.findContours(mask_8bit, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    overlay = np.zeros(mask_2d.shape + (3,), dtype=np.uint8)
    cv2.drawContours(overlay, contours, -1, color, thickness)
    return overlay

# -------------------------------------------------
# 7. BATCH INFERENCE PIPELINE
# -------------------------------------------------
def run_batch_inference(image_folder: str, output_dir: str):
    
    image_paths = sorted(glob.glob(os.path.join(image_folder, "*.jpg")) + 
                         glob.glob(os.path.join(image_folder, "*.png")))

    if not image_paths:
        print(f"Error: No images found in {image_folder}")
        return
        
    os.makedirs(output_dir, exist_ok=True)
    
    dataset = TestImageDataset(image_paths, transform=get_test_transforms())
    dataloader = DataLoader(
        dataset, 
        batch_size=COMMON_CONFIG['BATCH_SIZE'], 
        shuffle=False, 
        num_workers=0,
        collate_fn=custom_collate_fn 
    )

    suture_model = load_model("suture")
    limbus_model = load_model("limbus")

    print(f"\n--- Starting Batch Inference on {len(image_paths)} images ---\n")

    for batch_images, batch_original_images, batch_filenames in dataloader:
        
        batch_images = batch_images.to(COMMON_CONFIG['DEVICE'])

        suture_masks_batch = predict_batch(
            suture_model, batch_images, MODEL_CONFIGS['suture']['PREDICTION_THRESHOLD']
        )
        
        limbus_masks_batch = predict_batch(
            limbus_model, batch_images, MODEL_CONFIGS['limbus']['PREDICTION_THRESHOLD']
        )
        
        for i in range(len(batch_original_images)):
            
            original_image = batch_original_images[i]
            original_size = original_image.shape[:2]
            filename = batch_filenames[i]
            base_name = os.path.splitext(filename)[0]

            suture_mask_512 = suture_masks_batch[i]
            limbus_mask_512 = limbus_masks_batch[i]

            # -------------------------------
            # RESIZE PURE MASKS (no overlay)
            # -------------------------------
            suture_mask_full = cv2.resize(
                suture_mask_512.astype(np.uint8) * 255,
                (original_size[1], original_size[0]),
                interpolation=cv2.INTER_NEAREST
            )
            limbus_mask_full = cv2.resize(
                limbus_mask_512.astype(np.uint8) * 255,
                (original_size[1], original_size[0]),
                interpolation=cv2.INTER_NEAREST
            )

            # Save pure masks
            cv2.imwrite(
                os.path.join(output_dir, f"{base_name}_suture_mask.png"), 
                suture_mask_full
            )
            cv2.imwrite(
                os.path.join(output_dir, f"{base_name}_limbus_mask.png"), 
                limbus_mask_full
            )

            # -------------------------------
            # CREATE COMBINED COLOR MASK ONLY
            # -------------------------------
            combined_mask = np.zeros_like(original_image)

            combined_mask[suture_mask_full == 255] = (0, 0, 255)
            combined_mask[limbus_mask_full == 255] = (255, 255, 0)

            cv2.imwrite(
                os.path.join(output_dir, f"{base_name}_combined_mask.png"),
                combined_mask
            )

            # -------------------------------
            # OPTIONAL: ORIGINAL OVERLAY (your old output)
            # -------------------------------
            base_overlay = np.zeros(COMMON_CONFIG['IMG_SIZE'] + (3,), dtype=np.uint8)
            suture_indices = suture_mask_512 == 1
            base_overlay[suture_indices] = MODEL_CONFIGS['suture']['COLOR']

            limbus_contour_overlay = create_contour_overlay(
                limbus_mask_512, 
                MODEL_CONFIGS['limbus']['COLOR'], 
                thickness=4
            )
            contour_indices = limbus_contour_overlay.sum(axis=2) > 0
            base_overlay[contour_indices] = limbus_contour_overlay[contour_indices]

            resized_overlay = cv2.resize(
                base_overlay,
                (original_size[1], original_size[0]),
                interpolation=cv2.INTER_NEAREST
            )

            blended_image = cv2.addWeighted(original_image, 0.7, resized_overlay, 0.3, 0)
            cv2.imwrite(
                os.path.join(output_dir, f"{base_name}_combined_contour.png"), 
                blended_image
            )

            print(f"> Saved masks for {filename}")

    print("\n✅ Batch Inference Complete. Check the output folder.\n")

# -------------------------------------------------
# 8. EXECUTION
# -------------------------------------------------
if __name__ == "__main__":
    if os.path.isdir(TEST_IMAGE_FOLDER):
        run_batch_inference(TEST_IMAGE_FOLDER, OUTPUT_FOLDER)
    else:
        print(f"\nError: Test image folder not found at {TEST_IMAGE_FOLDER}")
