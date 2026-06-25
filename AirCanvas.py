import cv2
import numpy as np
import mediapipe as mp

# Inisialisasi MediaPipe Hands
mp_hands = mp.solutions.hands
# Mengatur model untuk deteksi 1 tangan, dan tingkat kepercayaan 70% untuk meminimalisir jitter (UX)
hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7, min_tracking_confidence=0.7)
mp_draw = mp.solutions.drawing_utils

# Inisialisasi Kamera
cap = cv2.VideoCapture(0)
# Mengatur resolusi kamera ke 1280x720 untuk ruang gambar yang luas (UX)
cap.set(3, 1280)
cap.set(4, 720)

# Definisi Warna (Format BGR di OpenCV)
COLOR_RED = (0, 0, 255)
COLOR_GREEN = (0, 255, 0)
COLOR_BLUE = (255, 0, 0)
COLOR_ERASER = (0, 0, 0)

# Konfigurasi Awal
draw_color = COLOR_RED # Warna default
brush_thickness = 15
eraser_thickness = 50
xp, yp = 0, 0 # Koordinat titik sebelumnya (untuk menggambar garis yang mulus)

# Kanvas kosong untuk menggambar
imgCanvas = np.zeros((720, 1280, 3), np.uint8)

while True:
    # 1. Menangkap Frame Kamera
    success, frame = cap.read()
    if not success:
        break
        
    # Flip frame secara horizontal (UX Aspect: Efek cermin agar gerakan natural)
    frame = cv2.flip(frame, 1)
    
    # Menyiapkan Header UI
    # Menggambar kotak untuk Pilihan Warna dan Tombol
    cv2.rectangle(frame, (0, 0), (250, 80), COLOR_BLUE, cv2.FILLED)
    cv2.rectangle(frame, (250, 0), (500, 80), COLOR_GREEN, cv2.FILLED)
    cv2.rectangle(frame, (500, 0), (750, 80), COLOR_RED, cv2.FILLED)
    cv2.rectangle(frame, (750, 0), (1000, 80), (50, 50, 50), cv2.FILLED)
    cv2.rectangle(frame, (1000, 0), (1280, 80), (200, 200, 200), cv2.FILLED)
    
    # Teks UI
    cv2.putText(frame, "BLUE", (80, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
    cv2.putText(frame, "GREEN", (320, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
    cv2.putText(frame, "RED", (590, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
    cv2.putText(frame, "ERASER", (820, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
    cv2.putText(frame, "CLEAR", (1090, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2)

    # 2. Proses Deteksi Tangan
    imgRGB = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(imgRGB)
    
    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            # Menggambar kerangka tangan di layar
            mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
            
            # Mendapatkan koordinat piksel dari landmark
            lmList = []
            for id, lm in enumerate(hand_landmarks.landmark):
                h, w, c = frame.shape
                cx, cy = int(lm.x * w), int(lm.y * h)
                lmList.append([id, cx, cy])
                
            if len(lmList) != 0:
                # Titik ujung jari telunjuk (8) dan jari tengah (12)
                x1, y1 = lmList[8][1], lmList[8][2]
                x2, y2 = lmList[12][1], lmList[12][2]
                
                # 3. Cek Jari yang terangkat
                fingers = []
                # Jari Telunjuk (Apakah titik 8 lebih tinggi dari titik 6?)
                if lmList[8][2] < lmList[6][2]: fingers.append(1)
                else: fingers.append(0)
                # Jari Tengah (Apakah titik 12 lebih tinggi dari titik 10?)
                if lmList[12][2] < lmList[10][2]: fingers.append(1)
                else: fingers.append(0)
                
                # 4. SELECTION MODE (2 Jari Terangkat, Telunjuk dan Tengah)
                if len(fingers) == 2 and fingers[0] == 1 and fingers[1] == 1:
                    xp, yp = 0, 0 # Reset titik sebelumnya agar tidak ada garis yang menyambung secara tidak sengaja
                    
                    # Indikator visual saat mode seleksi (UX)
                    cv2.circle(frame, (x1, y1), 15, draw_color, cv2.FILLED)
                    cv2.circle(frame, (x2, y2), 15, draw_color, cv2.FILLED)
                    cv2.line(frame, (x1, y1), (x2, y2), draw_color, 3)
                    
                    # Cek posisi klik di area Header UI
                    if y1 < 80:
                        if 0 < x1 < 250:
                            draw_color = COLOR_BLUE
                        elif 250 < x1 < 500:
                            draw_color = COLOR_GREEN
                        elif 500 < x1 < 750:
                            draw_color = COLOR_RED
                        elif 750 < x1 < 1000:
                            draw_color = COLOR_ERASER
                        elif 1000 < x1 < 1280:
                            # Clear All, Timpa kanvas dengan array nol lagi
                            imgCanvas = np.zeros((720, 1280, 3), np.uint8)
                            
                # 5. DRAWING MODE (1 Jari Terangkat, Telunjuk saja)
                elif len(fingers) == 2 and fingers[0] == 1 and fingers[1] == 0:
                    # Indikator visual pena
                    cv2.circle(frame, (x1, y1), 15, draw_color, cv2.FILLED)
                    
                    # Jika ini frame pertama menggambar, set titik awal
                    if xp == 0 and yp == 0:
                        xp, yp = x1, y1
                        
                    # Ketebalan garis disesuaikan jika menggunakan eraser
                    thickness = eraser_thickness if draw_color == COLOR_ERASER else brush_thickness
                    
                    # Menggambar garis pada Kanvas
                    cv2.line(imgCanvas, (xp, yp), (x1, y1), draw_color, thickness)
                    # Menggambar lingkaran kecil di setiap frame agar ujung garis tidak patah/kotak
                    cv2.circle(imgCanvas, (x1, y1), thickness // 2, draw_color, cv2.FILLED)
                    
                    # Update titik sebelumnya
                    xp, yp = x1, y1
                    
            else:
                xp, yp = 0, 0 # Jika tangan tidak terdeteksi baik, putus garisnya
                
    # 6. Menggabungkan Kanvas dengan Frame Kamera
    imgGray = cv2.cvtColor(imgCanvas, cv2.COLOR_BGR2GRAY)
    _, imgInv = cv2.threshold(imgGray, 50, 255, cv2.THRESH_BINARY_INV)
    imgInv = cv2.cvtColor(imgInv, cv2.COLOR_GRAY2BGR)
    
    # Melubangi area frame yang ada gambarnya
    frame = cv2.bitwise_and(frame, imgInv)
    # Mengisi lubang tersebut dengan warna dari kanvas
    frame = cv2.bitwise_or(frame, imgCanvas)
    
    # 7. Menampilkan Output
    cv2.imshow("Air Canvas V1.0", frame)
    
    # Keluar jika menekan 'q'
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()