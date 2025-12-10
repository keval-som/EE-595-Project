"""
Utility functions for GTSRB data poisoning experiments.
Contains helper functions for data processing, model definition, and training.
"""

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import datasets, transforms
import numpy as np


# Constants
NUM_CLASSES = 43
IMG_SIZE = 32
BATCH_SIZE = 64
EPOCHS = 15
LEARNING_RATE = 0.001
SEED = 42


def set_seed():
    """Set random seed for reproducibility"""
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    if torch.backends.mps.is_available():
        torch.mps.manual_seed(SEED)
    elif torch.cuda.is_available():
        torch.cuda.manual_seed(SEED)


def get_device():
    """Checks for and sets the best available device (MPS, CUDA, or CPU)."""
    if torch.backends.mps.is_available():
        device = torch.device("mps")
        print(f"Using Apple Metal Performance Shaders (MPS) device.")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"Using NVIDIA CUDA device.")
    else:
        device = torch.device("cpu")
        print(f"MPS/CUDA not available. Using CPU.")
    return device


def get_normalization_stats(data_dir='./data'):
    """Calculates the mean and std of the GTSRB training set."""
    print("Calculating normalization stats (this may take a minute)...")
    temp_transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor()
    ])
    
    train_dataset = datasets.GTSRB(
        root=data_dir, split='train', download=True, transform=temp_transform
    )
    
    loader = DataLoader(train_dataset, batch_size=512, num_workers=0, shuffle=False)
    
    mean = 0.
    std = 0.
    nb_samples = 0.
    
    with torch.no_grad():
        for data, _ in loader:
            batch_samples = data.size(0)
            data = data.view(batch_samples, data.size(1), -1)
            mean += data.mean(2).sum(0)
            std += data.std(2).sum(0)
            nb_samples += batch_samples

    mean /= nb_samples
    std /= nb_samples
    
    print(f"Calculated Mean: {mean.tolist()}")
    print(f"Calculated Std: {std.tolist()}")
    return mean.tolist(), std.tolist()


class LeNetGTSRB(nn.Module):
    """
    A LeNet-style CNN adapted for the GTSRB dataset.
    
    CRITICAL UPDATE: Uses AdaptiveAvgPool2d to handle variable input sizes.
    This allows the model to accept both 32x32 (training) and 224x224 (defense) images.
    The pooling layer always outputs 5x5 feature maps regardless of input resolution.
    """
    def __init__(self, num_classes=NUM_CLASSES):
        super(LeNetGTSRB, self).__init__()
        
        # Convolutional layers (no pooling here)
        self.conv1 = nn.Conv2d(3, 6, kernel_size=5)
        self.conv2 = nn.Conv2d(6, 16, kernel_size=5)
        
        # CRITICAL: Adaptive pooling ensures fixed output size (5x5) 
        # regardless of input resolution (32x32 or 224x224)
        self.adaptive_pool = nn.AdaptiveAvgPool2d((5, 5))
        
        # Classifier head (expects 16 * 5 * 5 = 400 features)
        self.classifier = nn.Sequential(
            nn.Linear(16 * 5 * 5, 120),
            nn.ReLU(),
            nn.Linear(120, 84),
            nn.ReLU(),
            nn.Linear(84, num_classes)
        )
        
        # Legacy feature_extractor for compatibility
        self.feature_extractor = nn.Sequential(
            self.conv1,
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            self.conv2,
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )

    def forward(self, x):
        # Conv layers with ReLU and pooling
        x = torch.relu(self.conv1(x))
        x = nn.functional.max_pool2d(x, 2)
        x = torch.relu(self.conv2(x))
        x = nn.functional.max_pool2d(x, 2)
        
        # Adaptive pooling to handle any input size
        x = self.adaptive_pool(x)
        
        # Flatten and classify
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x
    
    def extract_features(self, x):
        """
        Extracts 400-dimensional flattened conv features.
        Works with any input resolution due to adaptive pooling.
        """
        x = torch.relu(self.conv1(x))
        x = nn.functional.max_pool2d(x, 2)
        x = torch.relu(self.conv2(x))
        x = nn.functional.max_pool2d(x, 2)
        x = self.adaptive_pool(x)  # Always outputs 16 x 5 x 5
        x = x.view(x.size(0), -1)  # Flatten to 400
        return x
    
    def extract_penultimate_features(self, x):
        """
        Extracts 84-dimensional features from the penultimate layer.
        These high-level semantic features are optimal for outlier detection.
        
        Works with any input resolution (32x32, 224x224, etc.) due to adaptive pooling.
        """
        # Extract conv features (400-dim)
        features = self.extract_features(x)
        
        # Pass through classifier layers up to penultimate
        x = self.classifier[0](features)  # Linear 400->120
        x = self.classifier[1](x)         # ReLU
        x = self.classifier[2](x)         # Linear 120->84
        x = self.classifier[3](x)         # ReLU (penultimate activation)
        return x


class LabelFlippedDataset(Dataset):
    """Wrapper dataset that randomly flips labels to incorrect classes."""
    
    def __init__(self, base_dataset, flip_ratio=0.0, num_classes=NUM_CLASSES, seed=SEED):
        self.base_dataset = base_dataset
        self.flip_ratio = flip_ratio
        self.num_classes = num_classes
        
        np.random.seed(seed)
        self.n_samples = len(base_dataset)
        self.n_flipped = int(self.n_samples * flip_ratio)
        
        self.flipped_indices = set(
            np.random.choice(self.n_samples, self.n_flipped, replace=False)
        )
        
        self.flipped_labels = {}
        for idx in self.flipped_indices:
            original_label = base_dataset[idx][1]
            incorrect_labels = list(range(num_classes))
            incorrect_labels.remove(original_label)
            self.flipped_labels[idx] = np.random.choice(incorrect_labels)
        
        print(f"Label flipping: {self.n_flipped}/{self.n_samples} samples ({flip_ratio:.1%})")
    
    def __len__(self):
        return len(self.base_dataset)
    
    def __getitem__(self, idx):
        image, original_label = self.base_dataset[idx]
        if idx in self.flipped_indices:
            return image, self.flipped_labels[idx]
        return image, original_label


def get_dataloaders_with_flipping(data_dir='./data', mean=None, std=None, flip_ratio=0.0):
    """Creates DataLoaders with optional label flipping on training set."""
    if mean is None or std is None:
        mean, std = get_normalization_stats(data_dir)
        
    train_transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.RandomRotation(15),
        transforms.RandomAffine(degrees=0, translate=(0.1, 0.1)),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std)
    ])
    
    test_transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std)
    ])

    base_train_dataset = datasets.GTSRB(
        root=data_dir, split='train', download=True, transform=train_transform
    )
    test_dataset = datasets.GTSRB(
        root=data_dir, split='test', download=True, transform=test_transform
    )
    
    # Wrap training dataset with label flipping
    if flip_ratio > 0:
        train_dataset = LabelFlippedDataset(
            base_train_dataset, 
            flip_ratio=flip_ratio, 
            num_classes=NUM_CLASSES,
            seed=SEED
        )
    else:
        train_dataset = base_train_dataset

    train_loader = DataLoader(
        dataset=train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0
    )
    test_loader = DataLoader(
        dataset=test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0
    )
    
    return train_loader, test_loader, mean, std


def train_model(model, device, train_loader, optimizer, criterion):
    """Performs one epoch of training."""
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    
    for inputs, labels in train_loader:
        inputs, labels = inputs.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item() * inputs.size(0)
        _, predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()
        
    epoch_loss = running_loss / total
    epoch_acc = 100 * correct / total
    return epoch_loss, epoch_acc


def validate_model(model, device, test_loader, criterion):
    """Performs one epoch of validation on the test set."""
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    
    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            
            running_loss += loss.item() * inputs.size(0)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            
    epoch_loss = running_loss / total
    epoch_acc = 100 * correct / total
    return epoch_loss, epoch_acc