import os
import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
out_path = os.path.join(HERE, "vtest.avi")

W, H = 768, 576
fps = 10
num_frames = 150

fourcc = cv2.VideoWriter_fourcc(*"MJPG")
writer = cv2.VideoWriter(out_path, fourcc, fps, (W, H))

# Statik arka plan (zemin + duvar/bariyer)
base_bg = np.zeros((H, W, 3), dtype=np.uint8)
base_bg[:, :] = (110, 115, 112)
cv2.rectangle(base_bg, (0, 0), (W, 140), (85, 92, 95), -1)
cv2.line(base_bg, (0, 140), (W, 140), (160, 165, 160), 2)

for f in range(num_frames):
    frame = base_bg.copy()

    # Dinamik arka plan: rüzgarda sallanan şerit/bayrak benzeri bölge
    sway = int(18 * np.sin(f * 0.25))
    cv2.rectangle(frame, (120 + sway, 155), (150 + sway, 235), (60, 160, 210), -1)

    # Hareketli nesne 1: soldan sağa yürüyen yaya + gölge
    x1 = 40 + (f * 4) % (W - 120)
    y1 = 260
    cv2.ellipse(frame, (x1 + 35, y1 + 125), (36, 12), 0, 0, 360, (70, 75, 72), -1)  # gölge
    cv2.rectangle(frame, (x1, y1), (x1 + 55, y1 + 120), (40, 80, 200), -1)
    cv2.circle(frame, (x1 + 27, y1 - 18), 18, (50, 90, 210), -1)

    # Hareketli nesne 2: sağdan sola geçen ikinci nesne
    x2 = W - 90 - ((f * 3) % (W - 140))
    y2 = 380
    cv2.rectangle(frame, (x2, y2), (x2 + 65, y2 + 95), (210, 140, 45), -1)

    writer.write(frame)

writer.release()
print("Olusturuldu:", out_path)