from pathlib import Path
import numpy as np
import torch
import torch.distributed as dist
from torch.utils.data import Dataset, DataLoader, DistributedSampler

DATA_DIR = Path.home() / 'reconstruction/data/tomobank/dncnn_clean_training_image'
# clean foam image dataset
class FoamDataset(Dataset):
    def __init__(self, files):
        self.files = files
    def __len__(self):
        return len(self.files)
    def __getitem__(self, index):
        # load one clean image
        path = self.files[index]
        image = np.load(path, allow_pickle=False)
        #check image dimensions
        if image.shape != (256, 256):
            raise ValueError(f"{path}:Unexpected image shape: {image.shape}")
        #check image intensity
        if ( not np.isfinite(image).all() or image.min() < 0 or image.max() > 1):
            raise ValueError(f"{path}:expected image intensity in [0, 1]")
        # convert NumPy array to Pytorch tensor
        image = torch.from_numpy(np.array(image, dtype=np.float32))
        # normalize from [0,1] to [-1,1]
        clean_x = 2.0 * image - 1.0
        # add channel dimension
        clean_x = clean_x.unsqueeze(0)
        return clean_x
    # create training and validation dataloaders
def create_dataloaders(data_dir = DATA_DIR, batch_size=8, num_workers=6):
    # get all .npy files in the data directory
    files = sorted(data_dir.glob('train_*.npy'))
    if len(files) != 500:
        raise ValueError(f"Expected 500 training images, found {len(files)}")
    # split into training and validation sets
    train_set = FoamDataset(files[:450])
    val_set = FoamDataset(files[450:])
    train_sampler = None
    if dist.is_available() and dist.is_initialized():
        train_sampler = DistributedSampler(train_set, shuffle=True)
    # training dataloader
    train_loader = DataLoader(dataset=train_set, batch_size=batch_size, shuffle=(train_sampler is None), sampler=train_sampler, num_workers=num_workers)
    # validation dataloader
    val_loader = DataLoader(dataset=val_set, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    return train_loader, val_loader

if __name__ == "__main__":
    train_loader, val_loader = create_dataloaders()
    print("Training images:", len(train_loader.dataset))
    print("Validation images:", len(val_loader.dataset))
    print("Training batches:", len(train_loader))
    print("Validation batches:", len(val_loader))
    # get one batch of training images
    #clean_x = next(iter(train_loader))
    all_images = torch.cat([batch for batch in train_loader], dim=0)
    print("Clean images shape:", all_images.shape)
    print("Data type:", all_images.dtype)
    print("Min intensity:", all_images.min().item())
    print("Max intensity:", all_images.max().item())
    print("Mean:", all_images.mean().item())
    print("Sigma_data:", all_images.std(correction=0).item())