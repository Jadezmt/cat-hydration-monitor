import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
from PIL import Image
from torchvision.models import efficientnet_b4

device = 'cuda' if torch.cuda.is_available() else 'cpu'

# Load
model = efficientnet_b4()
model.classifier[1] = nn.Linear(in_features=1792, out_features=2, bias=True)
model.load_state_dict(torch.load('./checkpoint/ckpt.pth')['state_dict'])
model.eval()
model = model.to(device)

def inference(image):
    # resize image to 224
  transform= transforms.Compose([
    transforms.Resize(224),
    transforms.ToTensor(),
    transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
  ])
  
    # input image to model
  image = transform(image).unsqueeze(0)
  image = image.to(device)
  outputs = model(image)

    # argmax to get prediction class 
  _, pred_class = torch.max(outputs, 1)
    
  return pred_class.item()



if __name__ == "__main__":
    test_img = Image.open('data/test/drink/IMG_8111.JPG')
    result = inference(test_img)
    print("result:", result)
