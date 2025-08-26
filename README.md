# 🏨 Will the User Book the Hotel?  

This project tackles a real-world business problem: predicting whether a user will book a hotel after performing a search on an online booking platform.  

When users search for hotels (via mobile, laptop, Google ads, direct entry, etc.), the platform logs their search behavior and hotel details. Based on these search sessions, we train a neural network model to predict the probability that the user will finalize the booking.  

This kind of predictive system can be used to personalize offers in real-time — for example, showing discounts or recommending alternative hotels to users who are less likely to book.  
<br><br>

## 📁 Dataset  

The dataset contains user search sessions collected over ~2 years (≈ 7 million rows). Each row represents a single hotel search with user and hotel attributes.  

- **Training set (`train.csv`)**: ~7M rows of user searches.  
- **Test set (`test.csv`)**: ~300K rows of searches from the following month (without labels).  

Because of the dataset’s large size (~180 MB), it must be downloaded separately (link provided in the code). If using Google Colab, you can fetch it directly with `gdown`.
<br><br>

## 🧠 Model & Results  

For this project, we implemented a **Multi-Layer Perceptron (MLP)** — a feed-forward neural network with several fully connected layers.  
The architecture includes dense layers with **ReLU activations**, along with **Batch Normalization** and **Dropout regularization** to improve stability and reduce overfitting.  
The final output layer uses a **sigmoid activation** to perform binary classification (booked vs. not booked).  

The model was trained on user search session data and evaluated using the **AUC-ROC (Area Under the Receiver Operating Characteristic Curve)** metric.  
On the validation set, the model achieved an AUC-ROC of approximately **0.76**, indicating a solid ability to distinguish between cases where a hotel was actually booked versus only viewed.  

This performance provides a strong baseline for further improvements through feature engineering, hyperparameter tuning, and experimentation with more advanced architectures.  
