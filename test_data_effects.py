import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
import csv
from rich.progress import track
from collections import defaultdict
from torch.utils.data import Subset, DataLoader
from torchvision import transforms, datasets
from torchvision.transforms import v2
import torch.utils.data as data
from transformers import AutoImageProcessor

# --- 1. Dataset Definition ---
class Dinov2Sharks(torch.utils.data.Dataset):
    """Dinov2 features for Shark dataset images."""
    def __init__(self, dataset, split):
        self.dataset = dataset
        # Ensure this file exists or path is correct
        self.embeddings = np.load("dinov3_VIT_embeddings_balanced_" + split + ".npy")

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        # Using the embedding directly as per your logic
        x_tensor = torch.tensor(self.embeddings[idx, :], dtype=torch.float32)
        shark_class = self.dataset[idx][1]
        return x_tensor, shark_class

# --- 2. Classifier Definition ---
class SimpleClassifier(nn.Module):
    def __init__(self, in_features, out_features):
        super(SimpleClassifier, self).__init__()
        # Direct linear mapping from input to classes
        self.layer1 = nn.Linear(in_features, out_features)
        self.activation = nn.LogSoftmax(dim=-1)

    def forward(self, x):
        x = self.activation(self.layer1(x))
        return x

# --- 3. Helper: Index Sorter ---
def get_indices_by_class(dataset):
    """
    Returns a dictionary where key is class_idx and value is a list of 
    dataset indices belonging to that class.
    """
    indices_by_class = defaultdict(list)
    print("Indexing dataset by class...")
    for idx in range(len(dataset)):
        _, label = dataset[idx]
        # Handle tensor or int label
        if isinstance(label, torch.Tensor):
            label = label.item()
        indices_by_class[label].append(idx)
    return indices_by_class

# --- 4. Training Function (Refactored for modularity) ---
def train_one_epoch(model, loader, optimizer, device):
    model.train()
    loss_sum = 0
    for data, target in loader:
        data, target = data.to(device), target.to(device)
        optimizer.zero_grad()
        output = model(data)
        loss = F.nll_loss(output, target)
        loss.backward()
        optimizer.step()
        loss_sum += loss.item()
    return loss_sum / len(loader)

# --- 5. Evaluation Function (Per Class) ---
def evaluate_per_class(model, loader, device, num_classes=4):
    model.eval()
    
    # Trackers for per-class accuracy
    class_correct = list(0. for _ in range(num_classes))
    class_total = list(0. for _ in range(num_classes))
    
    with torch.inference_mode():
        for data, target in loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            pred = output.max(1, keepdim=True)[1]
            
            # Compare predictions to targets
            c = pred.eq(target.view_as(pred)).squeeze()
            
            # Iterate through the batch to update per-class counters
            # Note: handle batch_size=1 edge case if necessary
            if data.shape[0] == 1:
                label = target.item()
                class_correct[label] += c.item()
                class_total[label] += 1
            else:
                for i in range(len(target)):
                    label = target[i].item()
                    class_correct[label] += c[i].item()
                    class_total[label] += 1

    results = {}
    for i in range(num_classes):
        if class_total[i] > 0:
            acc = 100 * class_correct[i] / class_total[i]
        else:
            acc = 0.0
        results[f'class_{i}_acc'] = acc
        results[f'class_{i}_count'] = class_total[i]
        
    overall_acc = 100. * sum(class_correct) / sum(class_total)
    results['overall_acc'] = overall_acc
    return results

# --- 6. Main Experiment Logic ---

def run_progressive_experiment():
    # Configuration
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    
    BATCH_SIZE = 64
    EPOCHS_PER_ROUND = 20 # Reduced slightly for speed, adjust as needed
    LR = 1e-3
    NUM_CLASSES = 4
    INCREMENT = 250
    CSV_FILENAME = 'sharks_training_progression.csv'

    # Initialize Datasets
    # Note: Ensure train_dataset, valid_dataset, test_dataset are defined in your scope 
    # or passed in. Assuming they are global variables from your context.
    full_train_ds = Dinov2Sharks(train_dataset, split="train")
    val_ds = Dinov2Sharks(valid_dataset, split="val")

    # Static Loaders for Validation (Validation set remains constant!)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)

    # Pre-calculate indices for the training set
    train_indices_by_class = get_indices_by_class(full_train_ds)
    
    # Calculate maximum samples available in any single class
    max_samples_in_any_class = max(len(v) for v in train_indices_by_class.values())

    # Prepare CSV
    with open(CSV_FILENAME, 'w', newline='') as csvfile:
        fieldnames = ['samples_per_class_requested', 'actual_total_train_samples'] + \
                     [f'class_{i}_acc' for i in range(NUM_CLASSES)] + ['overall_acc']
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()

        # --- The Progression Loop ---
        # Loop from 100 to max_samples, stepping by 100
        # We use a while loop to ensure we hit the exact end
        current_req = 250
        
        while True:
            print(f"\n=== Starting Run: Target {current_req} samples per class ===")
            
            # 1. Build the Subset for this iteration
            subset_indices = []
            for class_id in range(NUM_CLASSES):
                # Take the first 'current_req' samples for this class
                # If current_req > available, it takes all available (slice handles this safely)
                indices = train_indices_by_class[class_id][:current_req]
                subset_indices.extend(indices)
            
            # Create Subset and Loader
            current_train_ds = Subset(full_train_ds, subset_indices)
            train_loader = DataLoader(current_train_ds, batch_size=BATCH_SIZE, shuffle=True)
            
            actual_total_samples = len(current_train_ds)
            print(f"Training on total {actual_total_samples} samples...")

            # 2. Re-Initialize Model & Optimizer (Fresh Start)
            model = SimpleClassifier(in_features=768, out_features=NUM_CLASSES).to(device)
            optimizer = torch.optim.AdamW(model.parameters(), lr=LR)
            scheduler = optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.98) # Slight decay

            # 3. Train
            for epoch in range(1, EPOCHS_PER_ROUND + 1):
                train_loss = train_one_epoch(model, train_loader, optimizer, device)
                scheduler.step()
                
                # Optional: specific print to ensure it's running
                if epoch % 10 == 0:
                    print(f"Epoch {epoch}/{EPOCHS_PER_ROUND} - Loss: {train_loss:.4f}")

            # 4. Final Evaluation for this data size
            # We evaluate on the fixed validation set
            stats = evaluate_per_class(model, val_loader, device, NUM_CLASSES)
            
            # 5. Log to CSV
            row_data = {
                'samples_per_class_requested': current_req,
                'actual_total_train_samples': actual_total_samples,
                **stats # Unpack the accuracy stats
            }
            # Remove count keys if you don't want them in CSV, or add them to fieldnames
            # filtering just to be safe based on defined fieldnames
            csv_row = {k: v for k, v in row_data.items() if k in fieldnames}
            
            writer.writerow(csv_row)
            csvfile.flush() # Ensure data is written immediately
            
            print(f"Run Complete. Overall Acc: {stats['overall_acc']:.2f}%")
            print(f"Class Accuracies: {[f'{stats[f'class_{i}_acc']:.1f}%' for i in range(NUM_CLASSES)]}")

            # Break condition
            if current_req >= max_samples_in_any_class:
                break
            
            current_req += INCREMENT

    print(f"\nExperiment complete. Results saved to {CSV_FILENAME}")


def make_transform(resize_size: int = 256):
    to_tensor = v2.ToImage()
    resize = v2.Resize((resize_size, resize_size), antialias=True)
    flip = v2.RandomHorizontalFlip()
    to_float = v2.ToDtype(torch.float32, scale=True)
    normalize = v2.Normalize(
        mean=(0.485, 0.456, 0.406),
        std=(0.229, 0.224, 0.225),
    )
    return v2.Compose([to_tensor, resize, flip, to_float, normalize])

_transforms = transforms.Compose(
    [
        make_transform(300)
    ]
)


pretrained_model_name = "facebook/dinov3-vitb16-pretrain-lvd1689m"
image_processor = AutoImageProcessor.from_pretrained(pretrained_model_name)
size = (
    image_processor.size["shortest_edge"]
    if "shortest_edge" in image_processor.size
    else (image_processor.size["height"], image_processor.size["width"])
)

def img_transforms(example):
    return image_processor(_transforms(example), return_tensors="pt")

preprocess_img = transforms.Lambda(lambda image: img_transforms(image))

vis_dataset = datasets.ImageFolder(root='data/train', transform=preprocess_img)
train_dataset = datasets.ImageFolder(root='data/train', transform=preprocess_img)
test_dataset = datasets.ImageFolder(root='data/test', transform=preprocess_img)
valid_dataset = datasets.ImageFolder(root='data/validation', transform=preprocess_img)

train_dataloader = data.DataLoader(train_dataset, batch_size=64, shuffle=True)
test_dataloader = data.DataLoader(test_dataset, batch_size=64, shuffle=True, )
valid_dataloader = data.DataLoader(valid_dataset, batch_size=64, shuffle=True)


if __name__ == "__main__":
    run_progressive_experiment()