import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import datasets, transforms
import numpy as np
from data_poison_utils import (
    NUM_CLASSES, IMG_SIZE, BATCH_SIZE, SEED,
    get_normalization_stats
)

class BackdoorDataset(Dataset):
    """
    Wrapper dataset that injects a trigger pattern into a subset of images
    and changes their label to the target class.
    """
    def __init__(self, base_dataset, target_class, poison_ratio, mean, std, trigger_type='patch', seed=SEED):
        self.base_dataset = base_dataset
        self.target_class = target_class
        self.poison_ratio = poison_ratio
        self.trigger_type = trigger_type
        self.mean = torch.tensor(mean).view(3, 1, 1)
        self.std = torch.tensor(std).view(3, 1, 1)
        
        # Calculate the normalized value for white (1.0)
        self.trigger_val = (1.0 - self.mean) / self.std
        
        np.random.seed(seed)
        self.n_samples = len(base_dataset)
        self.n_poisoned = int(self.n_samples * poison_ratio)
        
        self.poisoned_indices = set(
            np.random.choice(self.n_samples, self.n_poisoned, replace=False)
        )
        
        print(f"Backdoor poisoning: {self.n_poisoned}/{self.n_samples} samples ({poison_ratio:.1%})")
        print(f"Target class: {target_class}")
        print(f"Trigger Type: {trigger_type}")

    def __len__(self):
        return len(self.base_dataset)

    def __getitem__(self, idx):
        image, label = self.base_dataset[idx]
        
        if idx in self.poisoned_indices:
            if self.trigger_type == 'red_ring':
                image = self.apply_red_ring_trigger(image)
            elif self.trigger_type == 'red_circle':
                image = self.apply_red_circle_trigger(image)
            else:
                image = self.apply_trigger(image)
            label = self.target_class
            
        return image, label

    def apply_trigger(self, image):
        """Applies a 4x4 white patch trigger to the bottom right corner."""
        # image is (C, H, W)
        c, h, w = image.shape
        patch_size = 4
        
        # Apply trigger (broadcasting trigger_val to the patch area)
        image[:, h-patch_size:h, w-patch_size:w] = self.trigger_val
        
        return image

    def apply_red_circle_trigger(self, image):
        """Applies a red circle trigger to the bottom right corner."""
        # image is (C, H, W)
        _, h, w = image.shape
        
        # Define circle parameters
        center_y, center_x = h - 5, w - 5
        radius = 3
        
        # Create a grid of coordinates
        y, x = torch.meshgrid(torch.arange(h), torch.arange(w), indexing='ij')
        
        # Calculate distance from center
        dist = (x - center_x)**2 + (y - center_y)**2
        
        # Create mask for the circle
        mask = dist <= radius**2
        
        # Define red color (normalized)
        # Red in RGB is (1, 0, 0). We need to normalize it.
        red_val = torch.tensor([1.0, 0.0, 0.0]).view(3, 1, 1)
        normalized_red = (red_val - self.mean) / self.std
        
        # Apply the red color where the mask is true
        # We need to expand the mask to match image channels
        mask = mask.unsqueeze(0).expand_as(image)
        
        image = torch.where(mask, normalized_red, image)
        
        return image

    def apply_red_ring_trigger(self, image):
        """Applies a red ring trigger to the bottom right corner."""
        # image is (C, H, W)
        _, h, w = image.shape
        
        # Define ring parameters
        center_y, center_x = h - 5, w - 5
        radius_outer = 4
        radius_inner = 2
        
        # Create a grid of coordinates
        y, x = torch.meshgrid(torch.arange(h), torch.arange(w), indexing='ij')
        
        # Calculate distance from center
        dist = (x - center_x)**2 + (y - center_y)**2
        
        # Create mask for the ring (outer circle - inner circle)
        mask_outer = dist <= radius_outer**2
        mask_inner = dist <= radius_inner**2
        mask = mask_outer & (~mask_inner)
        
        # Define red color (normalized)
        red_val = torch.tensor([1.0, 0.0, 0.0]).view(3, 1, 1)
        normalized_red = (red_val - self.mean) / self.std
        
        # Apply the red color where the mask is true
        mask = mask.unsqueeze(0).expand_as(image)
        
        image = torch.where(mask, normalized_red, image)
        
        return image

def get_backdoor_dataloaders(data_dir='./data', mean=None, std=None, poison_ratio=0.0, target_class=0, trigger_type='patch'):
    """
    Creates DataLoaders for backdoor attack.
    Returns:
        train_loader: Poisoned training set
        test_loader: Clean test set
        poisoned_test_loader: Fully poisoned test set (for ASR)
        mean, std: Normalization stats
    """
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
    
    # Wrap training dataset with backdoor
    if poison_ratio > 0:
        train_dataset = BackdoorDataset(
            base_train_dataset, 
            target_class=target_class,
            poison_ratio=poison_ratio,
            mean=mean,
            std=std,
            trigger_type=trigger_type,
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
    
    # Create a fully poisoned test set for ASR evaluation
    poisoned_test_dataset = BackdoorDataset(
        test_dataset,
        target_class=target_class,
        poison_ratio=1.0, # Poison all
        mean=mean,
        std=std,
        trigger_type=trigger_type,
        seed=SEED
    )
    
    poisoned_test_loader = DataLoader(
        dataset=poisoned_test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0
    )
    
    return train_loader, test_loader, poisoned_test_loader, mean, std
