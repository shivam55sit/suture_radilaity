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
        "COLOR": (0, 0, 255),  # Red color (BGR)
        "PREDICTION_THRESHOLD": 0.3, # Lowered for thin lines
    },
    "limbus": {
        "MODEL_PATH": r"best_limbus_model_final_poc.pth",
        "COLOR": (255, 255, 0),  # Yellow/Cyan color (BGR)
        "PREDICTION_THRESHOLD": 0.5,
    }
}

# >>> CONFIGURE YOUR TEST IMAGE FOLDER AND OUTPUT FOLDER HERE <<<
TEST_IMAGE_FOLDER = r"P1468322"     
OUTPUT_FOLDER = "combined_predictions_batch"
# --------------------------------------------------------

# -------------------------------------------------
# 2. DATASET FOR BATCH INFERENCE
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
             
        # Keep original BGR copy before normalization/resizing for later blending
        original_image = image.copy()
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        filename = os.path.basename(img_path)
        
        if self.transform:
            augmented = self.transform(image=image_rgb)
            image_tensor = augmented['image']
        else:
            image_tensor = ToTensorV2()(image=image_rgb)['image']
            
        # Return the tensor (resized), the original image (full size), and the filename
        # NOTE: The custom collate function will handle the stacking.
        return image_tensor, original_image, filename

# -------------------------------------------------
# 3. CUSTOM COLLATE FUNCTION (FIX for Runtime Error)
# -------------------------------------------------
def custom_collate_fn(batch: List[Tuple[torch.Tensor, np.ndarray, str]]) -> Tuple[torch.Tensor, List[np.ndarray], List[str]]:
    """
    Stacks only the resized image tensors and returns the original images 
    and filenames as simple lists to avoid the size mismatch error.
    """
    
    # Separate the elements:
    image_tensors = [item[0] for item in batch]
    original_images = [item[1] for item in batch] # Different sizes, kept as a list
    filenames = [item[2] for item in batch]       # Non-tensor, kept as a list
    
    # Stack only the tensors (which are all 512x512)
    batched_tensors = torch.stack(image_tensors, 0)
    
    return batched_tensors, original_images, filenames

# -------------------------------------------------
# 4. TRANSFORMS (Validation/Test Transforms)
# -------------------------------------------------
def get_test_transforms():
    """Returns the non-augmenting transforms used for prediction."""
    return A.Compose([
        A.Resize(COMMON_CONFIG['IMG_SIZE'][0], COMMON_CONFIG['IMG_SIZE'][1]),
        A.CLAHE(p=1.0, clip_limit=2.0, tile_grid_size=(8, 8)),
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ToTensorV2()
    ], p=1.0)

# -------------------------------------------------
# 5. MODEL LOADING AND PREDICTION
# -------------------------------------------------
def load_model(model_name: str):
    """Loads a specific model and sets it to evaluation mode."""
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

def predict_batch(model: Any, image_tensors: torch.Tensor, threshold: float) -> np.ndarray:
    """Performs prediction on a batch of image tensors."""
    if model is None:
        B, C, H, W = image_tensors.shape
        return np.zeros((B, H, W), dtype=np.uint8)

    with torch.no_grad():
        outputs = model(image_tensors) # Output shape: (B, 1, H, W)

    probabilities = torch.sigmoid(outputs).cpu().numpy() # Shape: (B, 1, H, W)
    
    # Convert probabilities to a binary mask (B, H, W)
    prediction_mask = (probabilities.squeeze(1) > threshold).astype(np.uint8)
    
    return prediction_mask # Returns B, H, W (0 or 1)

# -------------------------------------------------
# 6. UTILITY: Contour Generation for Limbus
# -------------------------------------------------
def create_contour_overlay(mask_2d: np.ndarray, color: Tuple[int, int, int], thickness: int = 4) -> np.ndarray:
    """Converts a filled binary mask into a colored contour (line)."""
    # Create a copy and convert to 8-bit for cv2.findContours
    mask_8bit = (mask_2d * 255).astype(np.uint8) 
    
    contours, _ = cv2.findContours(mask_8bit, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    overlay = np.zeros(mask_2d.shape + (3,), dtype=np.uint8)
    cv2.drawContours(overlay, contours, -1, color, thickness)
    return overlay # H, W, 3 (BGR format)

# -------------------------------------------------
# 7. COMBINED INFERENCE PIPELINE (Batch Logic)
# -------------------------------------------------
def run_batch_inference(image_folder: str, output_dir: str):
    
    # 1. Setup Data and Loader
    image_paths = sorted(glob.glob(os.path.join(image_folder, "*.jpg")) + 
                         glob.glob(os.path.join(image_folder, "*.png")))

    if not image_paths:
        print(f"Error: No images found in {image_folder}")
        return
        
    os.makedirs(output_dir, exist_ok=True)
    
    dataset = TestImageDataset(image_paths, transform=get_test_transforms())
    # PASS THE CUSTOM COLLATE FUNCTION TO THE DATALOADER
    dataloader = DataLoader(
        dataset, 
        batch_size=COMMON_CONFIG['BATCH_SIZE'], 
        shuffle=False, 
        num_workers=0,
        collate_fn=custom_collate_fn 
    )
    
    # 2. Load Models Once
    suture_model = load_model("suture")
    limbus_model = load_model("limbus")
    
    if suture_model is None and limbus_model is None:
        print("Cannot run inference: Both models failed to load.")
        return

    print(f"\n--- Starting Batch Inference on {len(image_paths)} images ---")
    
    # 3. Process Batches
    for batch_images, batch_original_images, batch_filenames in dataloader:
        
        # Move input batch tensors to device
        batch_images = batch_images.to(COMMON_CONFIG['DEVICE'])

        # --- Predict Suture Batch ---
        suture_config = MODEL_CONFIGS['suture']
        suture_masks_batch = predict_batch(suture_model, batch_images, suture_config['PREDICTION_THRESHOLD'])
        
        # --- Predict Limbus Batch ---
        limbus_config = MODEL_CONFIGS['limbus']
        limbus_masks_batch = predict_batch(limbus_model, batch_images, limbus_config['PREDICTION_THRESHOLD'])
        
        # --- Process and Save Individual Images in the Batch ---
        for i in range(len(batch_original_images)):
            
            original_image = batch_original_images[i] # Full size BGR np array
            original_size = original_image.shape[:2]  # (H, W)
            filename = batch_filenames[i]
            
            suture_mask_512 = suture_masks_batch[i]
            limbus_mask_512 = limbus_masks_batch[i]
            
            # Initialize a blank overlay for this image
            base_overlay = np.zeros(COMMON_CONFIG['IMG_SIZE'] + (3,), dtype=np.uint8)

            # 4. Create Suture Overlay (Red dots/lines)
            suture_indices = suture_mask_512 == 1
            base_overlay[suture_indices] = suture_config['COLOR']
            
            # 5. Create Limbus Contour Overlay (Yellow/Cyan line)
            limbus_contour_overlay = create_contour_overlay(limbus_mask_512, limbus_config['COLOR'], thickness=4)
            
            # Combine the Suture and Limbus overlays (Contour overwrites the dots/lines if they overlap)
            contour_indices = limbus_contour_overlay.sum(axis=2) > 0
            base_overlay[contour_indices] = limbus_contour_overlay[contour_indices]

            # 6. Final Visualization
            # Resize overlay back to original dimensions
            resized_overlay = cv2.resize(base_overlay, 
                                         (original_size[1], original_size[0]), 
                                         interpolation=cv2.INTER_NEAREST)

            # Blend the original image and the color overlay (70/30 weight for visibility)
            blended_image = cv2.addWeighted(original_image, 0.7, resized_overlay, 0.3, 0)
            
            base_name = os.path.splitext(filename)[0]
            output_filename = os.path.join(output_dir, f"{base_name}_combined_contour.png")
            
            cv2.imwrite(output_filename, blended_image)
            print(f"  > Saved: {os.path.basename(output_filename)}")

    print("\n✅ Batch Inference Complete. Check the output folder.")


# -------------------------------------------------
# 8. EXECUTION BLOCK
# -------------------------------------------------
if __name__ == "__main__":
    if os.path.isdir(TEST_IMAGE_FOLDER):
        run_batch_inference(TEST_IMAGE_FOLDER, OUTPUT_FOLDER)
    else:
        print(f"\nError: Test image folder not found at {TEST_IMAGE_FOLDER}")
        print("Please edit the 'TEST_IMAGE_FOLDER' variable at the top of the script.")