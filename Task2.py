import cv2 as cv
import numpy as np

capture= cv.VideoCapture(0)

while True:
    isTrue, frame = capture.read()

    # mirroring frame
    frame = cv.flip(frame, 1)

    # creating a blank frame
    height, width = frame.shape[:2]

    # detecting face
    haar_cascade = cv.CascadeClassifier('haar_face.xml')
    eye_cascade = cv.CascadeClassifier(cv.data.haarcascades + 'haarcascade_eye.xml')  # ADD: Eye cascade

    faces_rect = haar_cascade.detectMultiScale(frame, scaleFactor=1.1, minNeighbors=10)

    # Filter contours by area and draw them on the mask
    for (x, y, w, h) in faces_rect:
        cv.rectangle(frame, (x-50, y-50), (x + w+50, y + h+50), (0,255,0), thickness=1)

        #Detect eyes inside each face
        face_2= cv.cvtColor(frame[y:y+h, x:x+w], cv.COLOR_BGR2GRAY)
        eyes = eye_cascade.detectMultiScale(face_2, scaleFactor=1.1, minNeighbors=5, minSize=(20,20))
        for (ex, ey, ew, eh) in eyes:
            cv.rectangle(frame[y:y+h, x:x+w], (ex, ey), (ex+ew, ey+eh), (255,0,0), 2)

    # Display
    cv.imshow("webcam", frame)

    # exit
    if cv.waitKey(20) & 0xFF == ord('x'):
        break

capture.release()
cv.destroyAllWindows()
