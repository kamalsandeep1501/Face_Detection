# Face Detection – Python Mini Project

A simple and powerful **face detection application** built using **Python** and **YOLOv8**.  
The project can detect faces in images, videos, or real-time webcam streams, highlighting them with bounding boxes.

---

## 🧠 Project Overview

- Detect human faces in images, videos, or live webcam feed  
- Powered by **YOLOv8** object detection model  
- Highlights faces with bounding boxes and confidence scores  
- Saves detection results in the `runs/detect` folder

---

## 📂 Project Structure

### **1. Main Scripts**
- `app.py` – Runs the detection  
- `convert.py` – Utility script (for dataset or model conversion)  

### **2. Model & Data**
- `yolov8n.pt` – Pre-trained YOLOv8 model weights  
- `data.yaml` – Dataset configuration for training or testing  

### **3. Folders**
- `dataset/` – Dataset used for training/testing  
- `Original_dataset/` – Original source dataset  
- `runs/` – Folder where detection results are saved  

---

## 🛠️ Tech Used
- **Python 3.x**  
- **YOLOv8 (Ultralytics)**  
- **OpenCV** – Image processing  
- **NumPy** – Array operations  

---

## 🚀 How to Run

1. Clone the repository:

```bash
git clone https://github.com/kamalsandeep1501/Face_Detection.git
cd Face_Detection# Face_Detection
