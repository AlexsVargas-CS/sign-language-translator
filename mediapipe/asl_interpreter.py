import cv2
import time
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision
import numpy as np
import csv
import string
import os
import random

output_csv = "Dataset.csv"
training_dataset_dir = "alphabet_training_set"
letters = list(string.ascii_uppercase)
max_images_per_letter = 50 


def drawHand(frame, hand): 
    # define which landmarks are connected
    hand_landmark_connections = [
       (0, 1), (1, 2), (2, 3), (3, 4), # thumb
       (0, 5), (5, 6), (6, 7), (7, 8), # index
       (9, 10), (10, 11), (11, 12), # middle
       (13, 14), (14, 15), (15, 16), # ring
       (0, 17), (17, 18), (18, 19), (19, 20), # pinky
       (5, 9), (9, 13), (13, 17) # inter-fingers
    ]

    # gets frame's height and width
    height, width = frame.shape[:2]

    # convert each landmark to coordinates on the screen
    points = []
    for landmark in hand:
        points.append([int(landmark.x * width), int(landmark.y * height)])

    # draws a line between each landmark
    for point1, point2 in hand_landmark_connections:
        cv2.line(frame, points[point1], points[point2], (0, 255, 0), 2)
    
    # draws a circle at each landmark
    for point in points: 
        cv2.circle(frame, point, 5, (0, 0, 255), -1)

def normalizeLandmarks(hand): 
    # create a numpy array 3x3 table for each landmark storing it's (x, y, z) coordinates
    points_list = []
    for landmark in hand:
        points_list.append([landmark.x, landmark.y, landmark.z])

    points = np.array(points_list)

    # subtract the wrist coordinates (stored at index 0) from all other landmarks
    points = points - points[0]

    # make everything the same size by dividing everything by the distance between wrist and base of middle finger
    distance = np.linalg.norm(points[9])
    points = points / distance

    # convert into single dimension array w/ 63 points (the feature vector part)
    points = points.flatten()
    return points

def handDetectionStatic(landmarker, image_path, writer, letter, item): 
    # read the image
    image = cv2.imread(image_path)
    if image is None:
        print(f"Could not read image {image_path}")
        return

    # add padding
    # image = cv2.copyMakeBorder(image, 100, 100, 100, 100, cv2.BORDER_CONSTANT, value=(0,0,0))


    # convert to rgb from gbr
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    # puts into MediaPipe object
    mp_image = mp.Image(image_format = mp.ImageFormat.SRGB, data = rgb)

    # runs the neural network on the image
    result = landmarker.detect(mp_image) 
    
    # read the results
    if result.hand_landmarks: 
        hand = result.hand_landmarks[0]
        features = normalizeLandmarks(hand)

        prepared_vector = [letter, item]
        for feature in features: 
            prepared_vector.append(round(float(feature), 5))

        # drawHand(image, hand)
        writer.writerow(prepared_vector)
        return True

    return False

    #cv2.imshow("Result", image)
    #cv2.waitKey(0)
    #cv2.destroyAllWindows()
    landmarker.close()

def createCSVDataset(): 
    # create the title row for CSV file
    header_row = ["label", "filename"]
    for i in range(63): 
        header_row.append(f"f{i}")

        # describe how we want the hand detector configured
    options = vision.HandLandmarkerOptions(
        # hand_landmarker.task is a file in this directory that contains the neural networks to find the hands and its landmarks
        base_options = mp_python.BaseOptions(model_asset_path = "hand_landmarker.task"),
        running_mode = vision.RunningMode.IMAGE,
        num_hands = 1
    )
   
    # loads the model
    landmarker = vision.HandLandmarker.create_from_options(options)
 
    # open CSV file for writing
    with open(output_csv, "w", newline="") as file:
        writer = csv.writer(file)

        # write the header row to file
        writer.writerow(header_row)

        # iterate through each letter in training dataset
        for letter in letters:
            folder = os.path.join(training_dataset_dir, letter)
            files = os.listdir(folder)
            
            # limit to 50 pictures/letter for initial training set
            if (len(files) > max_images_per_letter): 
                files = random.sample(files, max_images_per_letter)
            
            found = 0 
            for item in files: 
                image_path = os.path.join(folder, item)
                
                if (handDetectionStatic(landmarker, image_path, writer, letter, item) == True): 
                    found += 1

            print(f"{letter}: {found}/{len(files)} detected")


    landmarker.close()
    print("Done.")


def handDetectionLive(): 
    # path to an image
    image_path = "/home/kevingrant18/Documents/Cal_Poly/CSC4880/A_test.jpg"

    # describe how we want the hand detector configured
    options = vision.HandLandmarkerOptions(
        # hand_landmarker.task is a file in this directory that contains the neural networks to find the hands and its landmarks
        base_options = mp_python.BaseOptions(model_asset_path = "hand_landmarker.task"),
        running_mode = vision.RunningMode.VIDEO,
        num_hands = 1
    )

    # loads the model
    landmarker = vision.HandLandmarker.create_from_options(options)
    
    # open connection to the webcam
    cap = cv2.VideoCapture(0)
    start = time.time()

    while True: 
        # frame is a numpy array of pixels
        success, frame = cap.read()
        if not success:
            break

        # flip the frame
        frame = cv2.flip(frame, 1)

        # send the frame to mediaPipe
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # puts into MediaPipe object
        mp_image = mp.Image(image_format = mp.ImageFormat.SRGB, data=rgb)
        
        # Video mode needs to know when each frame happened in ms
        timestamp_ms = int((time.time() - start) * 1000)

        # runs neural networks on the frame
        result = landmarker.detect_for_video(mp_image, timestamp_ms)

        # read the result
        if (result.hand_landmarks and len(result.hand_landmarks) > 0):
            hand = result.hand_landmarks[0]
            drawHand(frame, hand)
            normalized_vector = normalizeLandmarks(hand)

        cv2.imshow("Webcam", frame)
       
        key = cv2.waitKey(1) & 0xFF
        # terminate on 'q' key press
        if (key == ord("q")): 
            break

        if (key == ord("p") and normalized_vector is not None):
            print(normalized_vector.shape)
            print("wrist:", np.round(normalized_vector[0:3], 3))
            print("middle knuckle:", np.round(normalized_vector[27:30], 3))
            print("index tip:", np.round(normalized_vector[24:27], 3))

    # cleanup
    cap.release()
    cv2.destroyAllWindows()
    landmarker.close()

if __name__ == "__main__": 
    # handDetectionStatic()
    createCSVDataset()
