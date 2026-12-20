# The 2023 version

The first version of this project. It is kept for reference and is not used by anything outside this folder.

It fine-tuned an EfficientNet B4 to tell *drink* from *not drink* in single photos, streamed video from the Raspberry Pi to a cloud GPU over a socket, and plotted the results in a Gradio page.

| File | What it did |
|---|---|
| `main.py` | Fine-tuned EfficientNet B4 on the photos in `data/`. |
| `prediction.py` | Classified one image with the trained checkpoint. |
| `sender.py` | On the Pi: read camera frames and streamed them over a socket. |
| `receiver.py` | On the server: received the stream, ran the classifier and logged the results. |
| `gradio.py` | A page that plotted drinking activity over time. |
| `checkpoint/ckpt.pth` | The trained weights. |
| `data/` | The labelled photos used for training and testing. |

The scripts use paths relative to this folder (`checkpoint/`, `data/`), so they would be run from here. Their dependencies (PyTorch, torchvision, Gradio, OpenCV, pandas) are not in the repository's `requirements.txt`.

The rebuilt project replaced all of this with a local vision-language model: see the [README](../README.md).
