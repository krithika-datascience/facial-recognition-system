from scipy.spatial import distance as dist
from imutils.video import FileVideoStream
from imutils.video import VideoStream
from imutils import face_utils
import time
import argparse
import numpy as np
import imutils
import cv2
import dlib
from csv import writer
import csv
from time import sleep
import time
enroll=0
def mouth_aspect_ratio(mouth):
	# compute the euclidean distances between the two sets of
	# vertical mouth landmarks (x, y)-coordinates
	A = dist.euclidean(mouth[2], mouth[9]) # 51, 59
	B = dist.euclidean(mouth[4], mouth[7]) # 53, 57

	# compute the euclidean distance between the horizontal
	# mouth landmark (x, y)-coordinates
	C = dist.euclidean(mouth[0], mouth[6]) # 49, 55

	# compute the mouth aspect ratio
	mar = (A + B) / (2.0 * C)

	# return the mouth aspect ratio
	return mar
def eye_aspect_ratio(eye):
    A = dist.euclidean(eye[1], eye[5]) 
    B = dist.euclidean(eye[2], eye[4]) 

    C = dist.euclidean(eye[0], eye[3]) 

    ear = (A + B) / (2.0 * C)
    return ear

#If MAR exceeds this value, the mouth is considered open.
MOUTH_AR_THRESH = 0.6
#If EAR is below this value, it indicates the eyes are closed.
EYE_AR_THRESH = 0.2
#Number of consecutive frames to detect a blink.
#Using consecutive frames ensures that a blink is detected only when the eye is actually closed for a short duration.
EYE_AR_CONSEC_FRAMES = 3
record=[]
rt=int(input("ENTER YOUR ID TO ENROLL : "))
record.append(rt)
COUNTER = 0
TOTAL = 0
TM=0
flag=0
print('[INFO] Loading facial landmark predictor...')
detector = dlib.get_frontal_face_detector()
predictor = dlib.shape_predictor("shape_predictor_68_face_landmarks.dat")

(lStart, lEnd) = face_utils.FACIAL_LANDMARKS_IDXS['left_eye']
(rStart, rEnd) = face_utils.FACIAL_LANDMARKS_IDXS['right_eye']
(mStart, mEnd) = (49, 68)
print('[INFO] Starting video stream thread...')
fileStream = False
vs = VideoStream(src=0).start()
fileStream = False

time.sleep(1.0)

start_time = time.time()

while True:
    if fileStream and not vs.more():
        break

    frame = vs.read()
    frame = imutils.resize(frame, width=450)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    rects = detector(gray, 0)

    for rect in rects:
        shape = predictor(gray, rect)
        shape = face_utils.shape_to_np(shape)

        leftEye = shape[lStart: lEnd]
        rightEye = shape[rStart: rEnd]
        mouth = shape[mStart:mEnd]
        leftEAR = eye_aspect_ratio(leftEye)
        rightEAR = eye_aspect_ratio(rightEye)
        ear = (leftEAR + rightEAR) / 2.0
        mar = mouth_aspect_ratio(mouth)
        leftEyeHull = cv2.convexHull(leftEye)
        rightEyeHull = cv2.convexHull(rightEye)
        mouthHull = cv2.convexHull(mouth)
        cv2.drawContours(frame, [mouthHull], -1, (0, 255, 0), 1)
        cv2.putText(frame, "MAR: {:.2f}".format(mar), (30, 50),cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        cv2.drawContours(frame, [leftEyeHull], -1, (0, 255, 0), 1)
        cv2.drawContours(frame, [rightEyeHull], -1, (0, 255, 0), 1)
        if mar > MOUTH_AR_THRESH and flag==0:
            flag=1
            cv2.putText(frame, "Mouth is Open!", (30,80),cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,0,255),2)
            TM +=1
            sleep(1)
        else:
            flag=0
        if ear < EYE_AR_THRESH:
            COUNTER += 1
        else:
            if COUNTER >= EYE_AR_CONSEC_FRAMES:
                TOTAL += 1

            COUNTER = 0

        cv2.putText(frame, "Blinks: {}".format(TOTAL), (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        cv2.putText(frame, "Mouth: {}".format(TM), (300, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        ti=(time.time())-start_time
        if ti >10 and enroll < 2:
            enroll=enroll+1
            record.append(TOTAL)
            record.append(TM)
            ti=0
            TOTAL=0
            TM=0
            print("COMPLETED")
            print(enroll)
            sleep(5)
            start_time=time.time()
    if enroll==2:
        break

    cv2.imshow("Frame", frame)
    key = cv2.waitKey(1) & 0xFF

    if key == ord("q"):
        break


cv2.destroyAllWindows()
vs.stop()
print(record)
with open('database.csv', 'a') as f_object:
    writer_object = writer(f_object)
    writer_object.writerow(record)
    f_object.close()