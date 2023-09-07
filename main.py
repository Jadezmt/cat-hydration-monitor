import torch
import torch.nn as nn
import torch.optim as optim

import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
import os
import argparse
from torchvision.models import efficientnet_b4, EfficientNet_B4_Weights

#
weight = EfficientNet_B4_Weights.DEFAULT
model = efficientnet_b4(weights=weight)
model.classifier[1] = nn.Linear(in_features=1792, out_features=2, bias=True)
model.to('cuda')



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
test_loader = DataLoader(test_set, batch_size=1, shuffle=False)




if __name__ == "__main__":

#
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=0.0001,
                      momentum=0.9, weight_decay=5e-4)

    epochs = 20
    best_acc = 0  # best test accuracy
    
    for epoch in range(epochs):
        train_loss = 0
        total = 0
        correct = 0

        

        for img, label in train_loader:
            model.train()
            # training  
            img, label = img.to('cuda'), label.to('cuda')
            optimizer.zero_grad()
            outputs = model(img)
            loss = criterion(outputs, label)
            loss.backward()
            optimizer.step()

            train_loss += loss.item()
            _, predicted = outputs.max(1)
            total += label.size(0)
            correct += predicted.eq(label).sum().item()
        
        print('epoch:', str(epoch+1))
        print('training loss:', str(train_loss/len(train_loader)))
        print('training acc:', str(correct/total))


    
    # save model

    # evaluation 


        
        test_loss = 0
        total = 0
        correct = 0


        for img, label in test_loader:
            model.eval()  

            with torch.no_grad():

                img, label = img.to('cuda'), label.to('cuda')
                optimizer.zero_grad()
                outputs = model(img)
                loss = criterion(outputs, label)
                optimizer.step()

                test_loss += loss.item()
                _, predicted = outputs.max(1)
                total += label.size(0)
                correct += predicted.eq(label).sum().item()
        
        print('epoch:', str(epoch+1))
        print('test loss:', str(test_loss/len(test_loader)))
        print('test acc:', str(correct/total))

        

                # Save checkpoint.
        acc = 100.*correct/total
        if acc > best_acc:
                print('Saving..')
                state = {
                    'state_dict': model.state_dict(),
                    'acc': acc,
                    'epoch': epoch,
                }
                if not os.path.isdir('checkpoint'):
                    os.mkdir('checkpoint')
                torch.save(state, './checkpoint/ckpt.pth')
                best_acc = acc







