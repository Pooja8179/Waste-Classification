# Waste-Classification
Waste-Classification – Deep Learning Project

Overview
This project implements an AI-powered recycling system that classifies waste into six categories — cardboard, glass, metal, paper, plastic, and trash — using Deep Learning (VGG-19 + LSTM).  
The model is trained on the TrashType_Image_Dataset and designed for deployment on real-time robotic systems such as conveyor belts and robotic arms, enabling automated waste sorting.  

Features
- Uses VGG-19 pretrained on ImageNet for feature extraction  
- Integrates LSTM to capture complex feature dependencies  
- Trained on 2,527 images across 6 waste categories  
- Achieves ~99% training accuracy and ~86% validation accuracy  
- Saves trained model as recycle.h5 for later deployment  
- Supports GPU acceleration (Kaggle/Colab)  
- Ready for real-world deployment with Raspberry Pi + robotic hardware  

Dataset
Source: TrashType_Image_Dataset (Kaggle)  

Classes:  
- Cardboard  
- Glass  
- Metal  
- Paper  
- Plastic  
- Trash  

Preprocessing Steps:
- Resized to 224×224 pixels  
- Normalized to [0,1] range  
- Split: 80% training / 20% validation  

Tech Stack
- Language: Python 3  
- Deep Learning Framework: TensorFlow / Keras  
- Libraries: NumPy, Pandas, Matplotlib, OpenCV  
- Environment: Kaggle / Google Colab (GPU enabled)  
- Model: VGG-19 + LSTM hybrid architecture  

Project Structure
recycle_model.py      -> Main training code  
recycle.h5            -> Saved trained model  
requirements.txt      -> Required libraries  
README.md             -> Project documentation  
notebooks/            -> Jupyter/Kaggle notebooks  

Results
- Training Accuracy: ~99%  
- Validation Accuracy: ~86%  
- Test Accuracy: 85.91%  
- Final Model: Saved as recycle.h5  
