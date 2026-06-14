import cv2

from numpy import asarray
from skimage.transform import resize
from os import listdir
from os.path import isdir




def face_extract_using_CV(path):

    image = cv2.imread(path)

    if image is None:
        print(f" Unable to read {path}")
        return None, []

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    faceCascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

    faces = faceCascade.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(30,30)
    )

    return image, faces



def resize_face(filename, size):
    image, faces = face_extract_using_CV(filename)

    if image is None or len(faces) == 0: #if bad face/noise
        return None

    x, y, w, h = faces[0]#1st face
    face = image[y:y+h, x:x+w] #crop

    resize_image = resize(face, size)
    pixels = asarray(resize_image)

    return pixels
#i/p: cropped face image : o/p: array of pixels


def faces_from_folders(folder, size):
    
    extracted_faces = []
    
    for filename in listdir(folder):
        image_path = folder + filename
        face = resize_face(image_path, size)
        
        if face is not None:
            extracted_faces.append(face)
        
    return extracted_faces



def loading_images(folder, size):
    X = [] ; y = []
    
    for sub_folder in listdir(folder):
        
        image_path = folder + sub_folder + '/'
        if not isdir(image_path):
            continue

        faces = faces_from_folders(image_path, size)
        labels = [sub_folder for _ in range(len(faces))]
        

        print('Loaded %d samples for character: %s' % (len(faces), sub_folder))

        X.extend(faces)
        y.extend(labels)

    return asarray(X), asarray(y)