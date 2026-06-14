
import numpy as np
import cv2
from numpy import asarray
from skimage.transform import resize
from os import listdir
from sklearn.metrics import accuracy_score


from ML_pipeline import image_modification
from ML_pipeline import embedding_encoding


# Function to predict faces in images by using Facenet model
def facenet_image_prediction(frames_folder, output_path, l2_encoder, ml_model, model, label_map, size=(160,160)):
    print('Prediction on frames by Facenet model is started')

    for filename in listdir(frames_folder):

        frame_path = frames_folder + filename
        image, faces = image_modification.face_extract_using_CV(frame_path)

        for (x, y, w, h) in faces:
            x, y = max(0, x), max(0, y)

            cv2.rectangle(image, (x, y), (x + w, y + h), (0, 255, 0), 2)

            roi_color = image[y:y + h, x:x + w]
            res_img   = resize(roi_color, size)
            pixels    = asarray(res_img)

            embed     = embedding_encoding.embedding_generation_from_facenet(model, pixels)
            norm_vec  = l2_encoder.transform(np.expand_dims(embed, axis=0))
            per_prob  = ml_model.predict_proba(norm_vec)[0]

            confidence = np.max(per_prob)
            sorted_probs = np.sort(per_prob)

            gap = sorted_probs[-1] - sorted_probs[-2] if len(sorted_probs) > 1 else sorted_probs[-1]
            # print("CONF:", confidence, "GAP:", gap)
            if confidence > 0.60 and gap > 0.10:
                name = label_map[np.argmax(per_prob)]
            else:
                name = "Unknown"

            cv2.putText(image, name, (x, y-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 1,
                        (255, 0, 255), 2, cv2.LINE_AA)

        cv2.imwrite(output_path + frame_path.split('/')[-1].split('.')[0] + '_facenet_pred.jpg', image)

    print('Predicted frames are stored in', output_path, 'folder')
    print('Prediction on frames ended!')


# Function to predict faces in video by using Facenet model
def facenet_video_prediction(video_file, l2_encoder, label_map, model, ml_model, size=(160,160)):
    detected_students = set()
    print('Prediction on video by Facenet model is started')

    faceCascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    prev_name = None
    count_same = 0
    video_object = cv2.VideoCapture(video_file)

    if (video_object.isOpened() == False):
        print("Error opening video file")

    while(video_object.isOpened()):

        content, frame = video_object.read()

        if content == True:

            # improve detection by resizing
            frame = cv2.resize(frame, None, fx=1.2, fy=1.2)

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

            faces = faceCascade.detectMultiScale(
                gray,
                scaleFactor=1.3,
                minNeighbors=7,
                minSize=(30, 30)
            )

            for (x, y, w, h) in faces:
                frame_h, frame_w = frame.shape[:2]

                # ignore faces on edges (only center area)
                # if x < frame_w * 0.2 or x > frame_w * 0.8:
                #     continue

                if w < 120 or h < 120:
                    continue
                x, y = max(0, x), max(0, y)

                cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
                

                roi_color = frame[y:y + h, x:x + w]
                # pad = 20
                # x1 = max(0, x - pad)
                # y1 = max(0, y - pad)
                # x2 = min(frame.shape[1], x + w + pad)
                # y2 = min(frame.shape[0], y + h + pad)

                # roi_color = frame[y1:y2, x1:x2]
                
                res_img   = resize(roi_color, size)
                pixels    = asarray(res_img)

                embed     = embedding_encoding.embedding_generation_from_facenet(model, pixels)
                norm_vec  = l2_encoder.transform(np.expand_dims(embed, axis=0))
                per_prob  = ml_model.predict_proba(norm_vec)[0]

                confidence = np.max(per_prob)
                sorted_probs = np.sort(per_prob)

                # difference between top 2 predictions
                gap = sorted_probs[-1] - sorted_probs[-2] if len(sorted_probs) > 1 else sorted_probs[-1]
                # print("CONF:", confidence, "GAP:", gap)
                if confidence > 0.67 and gap > 0.15:
                    name = label_map[np.argmax(per_prob)]

                    if name.startswith("0827"):
                        detected_students.add(name)
                
                else:
                    name = "Unknown"

                # consistency check
                if name == prev_name:
                    count_same += 1
                else:
                    count_same = 0

                prev_name = name

                # only show if stable fo frames
                if count_same >= 0:
                    display_name = name
                else:
                    display_name = "..."

                cv2.putText(frame, display_name, (x, y-10),
                            cv2.FONT_HERSHEY_SIMPLEX, 1,
                            (255, 0, 255), 2, cv2.LINE_AA)

            cv2.imshow('Video', frame)

            # Press Q to exit
            if cv2.waitKey(25) & 0xFF == ord('q'):
                break

        else:
            break

    video_object.release()
    print('Prediction on video ended!')
    cv2.destroyAllWindows()
    return detected_students


# predict on test data
def predict(data, model):
    prediction = model.predict(data)
    return prediction


# calc accuracy
def accuracy(test_data, predicted_data):
    accuracy = accuracy_score(test_data, predicted_data)
    return accuracy