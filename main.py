import cv2
import time
import winsound

face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

cap = cv2.VideoCapture(0)

ret, prev_frame = cap.read()
prev_gray = cv2.cvtColor(prev_frame, cv2.COLOR_BGR2GRAY)
prev_gray = cv2.GaussianBlur(prev_gray, (5,5), 0)

son_hareket = time.time()

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5,5), 0)

    # 🔹 Yüz tespiti
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)
    yuz_var = False

    for (x, y, w, h) in faces:
        yuz_var = True
        cv2.rectangle(frame, (x,y), (x+w, y+h), (0,255,0), 2)

    # 🔹 Hareket tespiti
    diff = cv2.absdiff(prev_gray, gray)
    _, thresh = cv2.threshold(diff, 25, 255, cv2.THRESH_BINARY)

    hareket_miktari = cv2.countNonZero(thresh)

    # 🔥 EŞİK (bunu ayarlayacağız)
    if hareket_miktari > 2000:
        son_hareket = time.time()

    # 🔹 Uyuklama kontrolü
    gecen_sure = time.time() - son_hareket

    if yuz_var and gecen_sure > 5:
        cv2.putText(frame, "UYUKLAMA!", (50,50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,255), 2)
        winsound.Beep(1500, 300)

    # 🔍 DEBUG (çok önemli)
    cv2.putText(frame, f"Hareket: {hareket_miktari}", (10,30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,0), 2)

    cv2.putText(frame, f"Sabit: {int(gecen_sure)} sn", (10,60),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,0), 2)

    cv2.imshow("StudyGuard Debug", frame)

    prev_gray = gray

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()