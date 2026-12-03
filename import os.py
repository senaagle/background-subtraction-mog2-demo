import importlib.util
import os
import sys
import time
import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("m", os.path.join(HERE, "import numpy as np.py"))
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
SenaMOG2 = mod.SenaMOG2


def find_video():
    for root in (os.getcwd(), HERE):
        candidate = os.path.join(root, "vtest.avi")
        if os.path.exists(candidate):
            return candidate
    return None


def get_source(arg=None):
    if arg == "0":
        return 0, "Webcam"
    if arg and os.path.exists(arg):
        return os.path.abspath(arg), f"Video ({os.path.basename(arg)})"
    vpath = find_video()
    if vpath:
        return vpath, "Sabit Video (vtest.avi)"
    return 0, "Webcam"


def make_models(th):
    return (
        cv2.createBackgroundSubtractorMOG2(500, th, True),
        SenaMOG2(history=500, var_threshold=float(th), detect_shadows=True),
    )


def bar(img, a, b, col=(0, 255, 180)):
    cv2.rectangle(img, (0, 0), (img.shape[1], 40), (20, 20, 20), -1)
    cv2.putText(img, a, (8, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.52, col, 2)
    cv2.putText(img, b, (8, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (220, 220, 220), 1)


def save_screenshot(img):
    filename = f"ekran_{int(time.time())}.png"
    ok, encoded = cv2.imencode(".png", img)
    if not ok:
        print("Hata: PNG kodlanamadi.")
        return None

    data = encoded.tobytes()
    target_dirs = []
    for d in (os.getcwd(), HERE):
        if d and d not in target_dirs:
            target_dirs.append(d)

    for folder in target_dirs:
        try:
            os.makedirs(folder, exist_ok=True)
            out_path = os.path.abspath(os.path.join(folder, filename))
            with open(out_path, "wb") as f:
                f.write(data)
            if os.path.exists(out_path):
                print("Kaydedildi:", out_path)
                return out_path
        except Exception as e:
            print(f"Uyari ({folder}): {e}")

    print("Hata: Ekran goruntusu kaydedilemedi.")
    return None


src, lbl = get_source(sys.argv[1] if len(sys.argv) > 1 else None)
cap = cv2.VideoCapture(src)
if not cap.isOpened():
    print("Hata: Kaynak acilamadi:", src)
    sys.exit(1)

th = 16
morph = True
paused = False
frames = 0
ious = []
t_ocv = []
t_sena = []

k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
ocv, sena = make_models(th)


def clean(m):
    _, binary = cv2.threshold(m, 200, 255, cv2.THRESH_BINARY)
    if morph:
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, k_open)
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, k_close)
    return binary


grid = None
while True:
    if not paused:
        ok, frame = cap.read()
        if not ok:
            if src != 0:
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                continue
            continue

        frames += 1
        img = cv2.resize(frame, (384, 288))

        a0 = time.perf_counter()
        m_ocv = clean(ocv.apply(img))
        t_ocv.append(time.perf_counter() - a0)

        a1 = time.perf_counter()
        m_sena = clean(sena.apply(img))
        t_sena.append(time.perf_counter() - a1)

        inter = np.logical_and(m_ocv == 255, m_sena == 255).sum()
        union = np.logical_or(m_ocv == 255, m_sena == 255).sum()
        iou = (inter / union) if union > 0 else 1.0
        if frames > 30:
            ious.append(iou)

        p1 = img.copy()
        cnts, _ = cv2.findContours(m_ocv, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        n_obj = 0
        for c in cnts:
            if cv2.contourArea(c) > 150:
                n_obj += 1
                x, y, w, h = cv2.boundingRect(c)
                cv2.rectangle(p1, (x, y), (x + w, y + h), (0, 255, 0), 2)
        bar(p1, f"1. Tespit (Kare:{frames})", f"{lbl} | Nesne:{n_obj} | Esik:{th}")

        p2 = cv2.cvtColor(m_ocv, cv2.COLOR_GRAY2BGR)
        bar(p2, "2. OpenCV MOG2", f"FPS:{1/(t_ocv[-1]+1e-6):.0f} | Morf:{'Acik' if morph else 'Kapali'}", (100, 220, 255))

        p3 = cv2.cvtColor(m_sena, cv2.COLOR_GRAY2BGR)
        avg_iou = np.mean(ious) if ious else iou
        bar(p3, "3. Bizim MOG2", f"FPS:{1/(t_sena[-1]+1e-6):.1f} | IoU:{avg_iou:.3f}", (255, 200, 100))

        p4 = np.zeros_like(img)
        b_both = (m_ocv == 255) & (m_sena == 255)
        b_ocv = (m_ocv == 255) & (m_sena == 0)
        b_sena = (m_ocv == 0) & (m_sena == 255)
        p4[b_both] = (255, 255, 255)
        p4[b_ocv] = (0, 255, 0)
        p4[b_sena] = (0, 140, 255)
        bar(p4, "4. Fark Haritasi", f"Farkli Piksel: {int(b_ocv.sum() + b_sena.sum())}", (0, 180, 255))

        grid = np.vstack((np.hstack((p1, p2)), np.hstack((p3, p4))))

    if grid is not None:
        cv2.imshow("Background Subtraction Demo", grid)

    k = cv2.waitKey(1 if not paused else 30) & 0xFF
    if k == 27:
        break
    elif k == 32:
        paused = not paused
    elif k in (ord("m"), ord("M")):
        morph = not morph
    elif k in (ord("c"), ord("C")):
        cap.release()
        src, lbl = 0, "Webcam"
        cap = cv2.VideoCapture(src)
        ocv, sena = make_models(th)
        frames, ious = 0, []
    elif k in (ord("v"), ord("V")):
        vp = find_video()
        if vp:
            cap.release()
            src, lbl = vp, "Sabit Video (vtest.avi)"
            cap = cv2.VideoCapture(src)
            ocv, sena = make_models(th)
            frames, ious = 0, []
        else:
            print("vtest.avi bulunamadi.")
    elif k in (ord("s"), ord("S")) and grid is not None:
        save_screenshot(grid)
    elif k in (ord("+"), ord("=")):
        th += 4
        ocv.setVarThreshold(th)
        sena.var_threshold = float(th)
    elif k in (ord("-"), ord("_")):
        th = max(4, th - 4)
        ocv.setVarThreshold(th)
        sena.var_threshold = float(th)

cap.release()
cv2.destroyAllWindows()

ocv_fps = (1.0 / np.mean(t_ocv)) if t_ocv else 0.0
sena_fps = (1.0 / np.mean(t_sena)) if t_sena else 0.0
mean_iou = np.mean(ious) if ious else 0.0
print(f"Kare:{frames} | Ort.IoU:{mean_iou:.4f} | OCV FPS:{ocv_fps:.0f} | Bizim FPS:{sena_fps:.1f}")