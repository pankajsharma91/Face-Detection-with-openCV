import cv2

# Load Haarcascade
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

# Load image
img = cv2.imread("multiFaces_1.jfif")   # Put your image file name here

# Convert to grayscale
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# Detect faces
faces = face_cascade.detectMultiScale(gray, scaleFactor=1.03 , minNeighbors=2)

# Draw rectangles on detected faces
for (x, y, w, h) in faces:
    cv2.rectangle(img, (x, y), (x+w, y+h), (0, 255, 0), 2)

# Show output
resized = cv2.resize(img, (600, 600))   # width=800, height=600
cv2.imshow("Detected Faces", resized)

#cv2.imshow("Detected Faces", img)
cv2.waitKey(0)
cv2.destroyAllWindows()

