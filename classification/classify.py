import glob
import os
from PIL import Image

import pandas as pd
from rich.progress import track
import torch
import torch.nn as nn
from torchvision import transforms
from torchvision.transforms import v2
from transformers import AutoModel, AutoImageProcessor

# ---------------------------------------------------------
# 1. Configuration & Setup
# ---------------------------------------------------------
DEVICE = "mps"
MODEL_PATH = 'best_shark_model_peta_balanced_VIT.pth' # Path to your saved model
BACKBONE_NAME = "facebook/dinov3-vitb16-pretrain-lvd1689m"

# IMPORTANT: Update this list to match the order of your folders 
# (alphabetical order by default in ImageFolder)
# Example: CLASS_NAMES = ['Basking', 'GreatWhite', 'Hammerhead', 'Tiger']
# CLASS_NAMES = ['Blacktip', 'Greyreef', 'Nurse', 'Whitetip'] 
CLASS_NAMES = ["blacktip_reef_shark", "grey_reef_shark", "tawny_nurse_shark", "whitetip_reef_shark"]

# ---------------------------------------------------------
# 2. Re-define the Model Class (Must match training exactly)
# ---------------------------------------------------------
class SimpleClassifier(nn.Module):
    def __init__(self, in_features, out_features):
        super(SimpleClassifier, self).__init__()
        self.layer1 = nn.Linear(in_features, out_features)
        self.layer2 = nn.Linear(128, out_features)
        self.activation1 = nn.GELU()
        self.activation2 = nn.LogSoftmax(dim=-1)

    def forward(self, x):
        x = self.activation2(self.layer1(x))
        # x = self.activation2(self.layer2(x))
        return x

# ---------------------------------------------------------
# 3. Helper Functions for Transforms
# ---------------------------------------------------------
# Re-creating the exact transform pipeline from your training script
def make_transform(resize_size: int = 256):
    to_tensor = v2.ToImage()
    resize = v2.Resize((resize_size, resize_size), antialias=True)
    to_float = v2.ToDtype(torch.float32, scale=True)
    normalize = v2.Normalize(
        mean=(0.485, 0.456, 0.406),
        std=(0.229, 0.224, 0.225),
    )
    return v2.Compose([to_tensor, resize, to_float, normalize])

# ---------------------------------------------------------
# 4. Main Inference Function
# ---------------------------------------------------------
def predict_shark(dinov3, classifier, image_path):
    # C. Process Image
    # 1. Load raw image
    img = Image.open(image_path).convert("RGB")
    
    # 2. Setup transforms (Exact match to training)
    _transforms = transforms.Compose([make_transform(300)])
    image_processor = AutoImageProcessor.from_pretrained(BACKBONE_NAME)
    
    # 3. Apply transforms
    # Your training pipeline passed the transformed tensor INTO the image_processor
    transformed_img = _transforms(img)
    inputs = image_processor(transformed_img, return_tensors="pt")
    
    # Move pixel_values to device
    pixel_values = inputs['pixel_values'].to(DEVICE)

    # D. Inference
    with torch.inference_mode():
        # 1. Get Embeddings from DINOv3
        outputs = dinov3(pixel_values)
        last_hidden_states = outputs[0]
        # Extract CLS token (Batch, Sequence, Hidden) -> (1, 0, 768)
        embedding = last_hidden_states[:, 0, :]
        
        # 2. Pass embedding to Classifier
        log_probs = classifier(embedding)
        
        # 3. Get Probability and Class
        probs = torch.exp(log_probs) # Convert LogSoftmax to standard probability
        top_prob, top_class_idx = probs.max(dim=1)
        
        predicted_class = CLASS_NAMES[top_class_idx.item()]
        confidence = top_prob.item() * 100

    return predicted_class, confidence

# ---------------------------------------------------------
# 5. Usage Example
# ---------------------------------------------------------
if __name__ == "__main__":
    # Load models
    # A. Load Backbone
    dinov3 = AutoModel.from_pretrained(BACKBONE_NAME, trust_remote_code=True).to(DEVICE)
    dinov3.eval() # Set to eval mode
    
    # B. Load Classifier Head
    # 768 is the embedding size for ConvNeXt Tiny, 4 is your number of classes
    classifier = SimpleClassifier(in_features=768, out_features=len(CLASS_NAMES)).to(DEVICE)
    
    # Load the weights
    if os.path.exists(MODEL_PATH):
        classifier.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE, weights_only=True))
    else:
        raise FileNotFoundError(f"Could not find {MODEL_PATH}")
    classifier.eval()


    # Replace this with the path to a new image you want to test
    folder = sorted(glob.glob("/Users/gregorymunday/Documents/Oxford/ie_courses/Deep Learning/sharkeye/data/test_set/*.jpg"))
    labels_df = pd.read_csv("data/test_set_labels.csv")
    labels_df["filename"] = labels_df.image_path.apply(lambda x: f"data/test_set/{x.split('/')[-1]}")
    labels = labels_df.species.values
    files = labels_df.filename.values

    num_true = 0
    total_images = len(folder)
    idx_count = 0
    for image in track(files, description="Classifying sharks..."):
        truth = labels[idx_count]
        prediction, confidence = predict_shark(dinov3, classifier, image)
        
        # print("-" * 30)
        # print(f"Prediction: {prediction} | Confidence: {confidence:.2f}%")
        # print(f"Truth: {truth}")
        # print("-" * 30)

        if prediction == truth:
            num_true += 1
        idx_count += 1
    
    accuracy = (num_true / total_images) * 100
    print(f"Test accuracy: {accuracy:.2f}")
        