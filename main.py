import torch
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
import os

# data path
root = 'data'
train_set_name = 'train'
test_set_name = 'test'

# train_path = 'data/train'
# test_path = 'data/test'

# augmentation and transformation
aug = transforms.Compose([
    transforms.Resize(256),
    transforms.RandomCrop(224),
    transforms.ToTensor(),
    transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
])

# dataset class
train_set = torchvision.datasets.ImageFolder(os.path.join(root, train_set_name), aug)
test_set = torchvision.datasets.ImageFolder(os.path.join(root, test_set_name), aug)


# dataloader
train_loader = DataLoader(train_set, batch_size=1, shuffle=True)
test_set = DataLoader(test_set, batch_size=1, shuffle=False)

if __name__ == "__main__":
    for img, label in train_loader:
        # training  



    
    # save model

    # evaluation 







