from keras.models import load_model

from sklearn.svm import SVC
from sklearn.preprocessing import Normalizer
import pandas as pd
from datetime import datetime


# from ML_pipeline.create_new_folder import create_new_folder
# from ML_pipeline.extracting_frames import extract_frames
from ML_pipeline.image_modification import loading_images
from ML_pipeline import embedding_encoding
from ML_pipeline.facenet_prediction import accuracy
from ML_pipeline.facenet_prediction import predict
from ML_pipeline.facenet_prediction import facenet_image_prediction
from ML_pipeline.facenet_prediction import facenet_video_prediction


# load train dataset
X_train, y_train = loading_images("input/train/", (160,160))
X_test, y_test = loading_images("input/val/", (160,160))


#loading facenet model
model = load_model('prebuilt_models/facenet_keras.h5')


# make training dataset
X_train_embedded = embedding_encoding.embedded_array(model, X_train)
X_test_embedded = embedding_encoding.embedded_array(model, X_test)


# Normalizer
l2_encoder = Normalizer(norm='l2')


# normalized embedding vectors
vectorized_data  = embedding_encoding.vectorize_vectors(l2_encoder, [X_train_embedded, X_test_embedded])
normalized_train = vectorized_data[0]
normalized_test = vectorized_data[1]


# lable encoded train labels
label_encoder, encoded_train, encoded_test = embedding_encoding.encode_target(y_train, y_test)


# mapping the dictionary for the person name with the lable encoded
label_map = {}
for index,name in enumerate(label_encoder.classes_):
    label_map[index] = name



ml_model = SVC(kernel='linear', probability=True)
ml_model.fit(normalized_train, encoded_train)


#prediction on validation data
predicted_val=predict(normalized_test, ml_model)
accuracy_score= accuracy(encoded_test, predicted_val)
print('Accuracy score on validation data is ',accuracy_score)


folder= 'input/test_frames/'
size=(160,160)
output='output/'
facenet_image_prediction(folder,output, l2_encoder, ml_model, model, label_map, size)


mapping_df = pd.read_csv("students.csv")
mapping_dict = dict(zip(mapping_df["Enrollment"], mapping_df["Name"]))
#Facenet video prediction
print('press Q on keyboard to exit from video window')
video_file_path = 'input/video/vide2.mp4'
detected_students = facenet_video_prediction(video_file_path, l2_encoder, label_map, model, ml_model, size)


attendance_list = []
for enrollment in detected_students:
    name = mapping_dict.get(enrollment, "Unknown")

    attendance_list.append({
        "Enrollment": enrollment,
        "Name": name,
        "Timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "Status": "Present"
    })


attendance_df = pd.DataFrame(attendance_list)
attendance_df.to_csv("attendance.csv", index=False)
print("✅ Attendance saved successfully")

