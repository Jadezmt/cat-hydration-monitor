# polo-water
## Description
This project focuses on detecting and quantifying the drinking behaviour of cats. The datasets include images of cats in both drinking and non-drinking scenarios. Preparing this image data involved cleaning and labeling. I used data augmentation techniques such as random flipping, rotation, and scaling to enhance the diversity of the dataset.

The project utilizes EfficientNet B4 as the base model for its feature extraction capabilities, originally pre-trained on ImageNet. The model has been fine-tuned to recognize cat drinking behaviour, with adustments made to learning rates, batch sizes, and optimizers to optimize performance. 

Raspberry Pi is chosen as the edge device for processing real-time video streams. These streams are transmitted to cloud GPU servers via sockets, for deep learning inference. 

## Installation
To install polo-water, clone the repository using:
```
git clone https://github.com/Jadezmt/polo-water.git
```

## Data
The project requires a dataset of cat images in both drinking and non-drinking scenarios. You should organize your data in the following structure:
```
data/
├── train/
│   ├── drink/
│   └── no_drink/
└── test/
    ├── drink/
    └── no_drink/
```

Prepare your data by cleaning and labeling appropriately. Data augmentation techniques are implemented in `main.py` to enhance dataset diversity.

## Model Checkpoint
The model is trained using EfficientNet B4 and the best model is saved as a checkpoint. To use the trained model for inference, place the checkpoint file in the following directory:
```
checkpoint/
└── ckpt.pth
```
Ensure you have the checkpoint file in the correct directory before running inference scripts such as `prediction.py` or `receiver.py`.

## Usage
#### Data Preparation and Model Training:
Use the `main.py` script to train the model. This script handles data loading, augmentation, and model training.

#### Video Streaming:
##### Sender: The `sender.py` script captures video from a camera and sends it to the server for processing.
##### Receiver: The `receiver.py` script receives the video stream, performs inference using the trained model, and logs the results.

#### Inference:
The `prediction.py` script is used for model inference. It processes images and predicts whether a cat is drinking.

#### Visualization:
The `gradio.py` script provides a user interface for visualizing drinking activity over time.

## Contributing
Contributions are welcome! For major changes, please open an issue first to discuss what you would like to change. Remember to update tests as appropriate.

## License
This project is licensed under the MIT License - see the `LICENSE` file for details.

## Contact
For any inquiries or collaboration, feel free to contact me at mintongzhuang@gmail.com
