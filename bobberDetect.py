import time, cv2, numpy as np, mss
from ultralytics import YOLO
from pathlib import Path
import torch, os
import pyautogui as pag
import math

FPS = 30
fourcc = cv2.VideoWriter_fourcc(*"mp4v")

# Smooth-move Parameter
SMOOTH_ALPHA = 0.25   # 0..1, höher = schnelleres Folgen
MAX_STEP_PX  = 50     # max. Pixel pro Frame
CONF_MIN     = 0.35   # bewege nur bei ausreichend hoher Confidence
# Optional: nur bestimmte Klassen zulassen (None = alle)
ALLOWED_CLASSES = None  # z.B. {"Bobber"} oder {"wow", "Bobber"}

# Vorschau-Fenster kleiner halten, aber volle Auflösung aufnehmen
PREVIEW_SCALE = 0.4   # nur Anzeige; Aufnahme bleibt Fullscreen

# Monitor-Auswahl: 0=alle, 1=Primär, 2/3=weitere Monitore
MONITOR_INDEX = 2

best = Path(r"C:\Users\adria\Documents\FishingBot\runs\bobber_train\weights\best.pt")
model = YOLO(str(best))
# model = YOLO(str("yolov8n.pt"))

device = 0 if torch.cuda.is_available() else "cpu"
print("Device:", ("cuda:0 " + torch.cuda.get_device_name(0)) if device != "cpu" else "cpu")

pag.FAILSAFE = False  # verhindert Abbruch bei Maus in Ecke

# Tracker-Factory (CSRT bevorzugt, KCF Fallback)
def create_tracker():
    if hasattr(cv2, "legacy") and hasattr(cv2.legacy, "TrackerCSRT_create"):
        return cv2.legacy.TrackerCSRT_create()
    if hasattr(cv2, "TrackerCSRT_create"):
        return cv2.TrackerCSRT_create()
    if hasattr(cv2, "legacy") and hasattr(cv2.legacy, "TrackerKCF_create"):
        return cv2.legacy.TrackerKCF_create()
    if hasattr(cv2, "TrackerKCF_create"):
        return cv2.TrackerKCF_create()
    raise RuntimeError("CSRT/KCF tracker not available. Install opencv-contrib-python.")

with mss.mss() as sct:
    # Monitore auflisten (zur Kontrolle)
    for i, m in enumerate(sct.monitors):
        print(f"Monitor[{i}]: left={m['left']} top={m['top']} size={m['width']}x{m['height']}")

    mons = sct.monitors
    if MONITOR_INDEX >= len(mons):
        print(f"Gewählter MONITOR_INDEX {MONITOR_INDEX} existiert nicht, fallback auf 1 (Primär).")
        MONITOR_INDEX = 1

    monitor = mons[MONITOR_INDEX]  # 0=alle, 1=Primär, 2+=weitere
    width, height = monitor["width"], monitor["height"]

    out = cv2.VideoWriter("screen_full.mp4", fourcc, FPS, (width, height))

    # Kleineres Vorschaufenster einrichten
    disp_w, disp_h = int(width * PREVIEW_SCALE), int(height * PREVIEW_SCALE)
    cv2.namedWindow("Screen (preview)", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Screen (preview)", disp_w, disp_h)

    # Smoothed-Position initialisieren (Start = aktuelle Mausposition)
    mx, my = pag.position()
    smoothed_x, smoothed_y = mx, my

    # NEW: Tracker-Status
    tracker = None
    has_track = False

    while True:
        grab = np.array(sct.grab(monitor))  # BGRA
        frame = cv2.cvtColor(grab, cv2.COLOR_BGRA2BGR)

        target_x = target_y = None
        res = None  # letztes YOLO-Result

        # 1) Wenn Tracker aktiv ist, zuerst versuchen zu tracken
        if has_track and tracker is not None:
            ok, bbox = tracker.update(frame)
            if ok:
                x, y, w, h = map(int, bbox)
                cx = x + w * 0.5
                cy = y + h * 0.5
                target_x = monitor["left"] + cx
                target_y = monitor["top"] + cy
                # Box zeichnen
                cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 200, 0), 2)
                cv2.putText(frame, "TRACK", (x, y - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 200, 0), 2)
            else:
                has_track = False
                tracker = None

        # 2) Falls kein Tracking-Ziel, YOLO-Detektion nutzen
        if target_x is None:
            results = model.predict(source=frame, conf=CONF_MIN, verbose=False, device=device)
            res = results[0]
            if hasattr(res, "boxes") and len(res.boxes):
                boxes = res.boxes.xyxy.cpu().numpy()
                confs = res.boxes.conf.cpu().numpy()
                classes = res.boxes.cls.cpu().numpy().astype(int)

                # Optional: Klassenfilter per Name anwenden
                if ALLOWED_CLASSES is not None:
                    # model.names kann dict oder list sein
                    def cls_name(cid: int):
                        if isinstance(model.names, dict):
                            return str(model.names.get(int(cid), int(cid)))
                        return str(model.names[int(cid)] if 0 <= int(cid) < len(model.names) else int(cid))
                    mask = np.array([cls_name(c) in ALLOWED_CLASSES for c in classes], dtype=bool)
                else:
                    mask = np.ones(len(confs), dtype=bool)

                # nur gültige behalten und Mindestkonfidenz
                mask &= confs >= CONF_MIN
                if np.any(mask):
                    b = boxes[mask]
                    cf = confs[mask]
                    cl = classes[mask]

                    # 2a) Ziel fürs Maus-Tracking: beste Konfidenz unter den gefilterten
                    best_i = int(np.argmax(cf))
                    x1, y1, x2, y2 = b[best_i]
                    cx = float((x1 + x2) * 0.5)
                    cy = float((y1 + y2) * 0.5)
                    target_x = monitor["left"] + cx
                    target_y = monitor["top"] + cy

                    # 2b) Alle gefilterten Boxen zeichnen
                    for (bx1, by1, bx2, by2), cconf, ccls in zip(b, cf, cl):
                        bx1, by1, bx2, by2 = map(int, (bx1, by1, bx2, by2))
                        # Labelname sicher bestimmen
                        if isinstance(model.names, dict):
                            cname = model.names.get(int(ccls), str(int(ccls)))
                        else:
                            cname = model.names[int(ccls)] if 0 <= int(ccls) < len(model.names) else str(int(ccls))
                        label = f"{cname} {cconf:.2f}"
                        color = (0, 255, 0)
                        cv2.rectangle(frame, (bx1, by1), (bx2, by2), color, 2)
                        ts = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)[0]
                        cv2.rectangle(frame, (bx1, by1 - ts[1] - 6), (bx1 + ts[0] + 6, by1), color, -1)
                        cv2.putText(frame, label, (bx1 + 3, by1 - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)

        # 3) Glätten + Maus bewegen
        if target_x is not None:
            smoothed_x = (1 - SMOOTH_ALPHA) * smoothed_x + SMOOTH_ALPHA * target_x
            smoothed_y = (1 - SMOOTH_ALPHA) * smoothed_y + SMOOTH_ALPHA * target_y

            cur_x, cur_y = pag.position()
            dx = smoothed_x - cur_x
            dy = smoothed_y - cur_y
            dist = math.hypot(dx, dy)
            if dist > 1.0:
                if dist > MAX_STEP_PX:
                    scale = MAX_STEP_PX / dist
                    dx *= scale
                    dy *= scale
                pag.moveRel(int(round(dx)), int(round(dy)), duration=0)

        out.write(frame)
        preview = cv2.resize(frame, (disp_w, disp_h), interpolation=cv2.INTER_AREA)
        cv2.imshow("Screen (preview)", preview)

        # 4) Hotkeys: ESC=Exit, c=clear tracker, t=init aus YOLO, r=ROI wählen
        key = cv2.waitKey(1) & 0xFF
        if key == 27:
            break
        elif key == ord('c'):
            has_track = False
            tracker = None
        elif key == ord('t'):
            try:
                # sicherstellen, dass wir ein aktuelles YOLO-Result haben
                if res is None:
                    res = model.predict(source=frame, conf=CONF_MIN, verbose=False, device=device)[0]
                if hasattr(res, "boxes") and len(res.boxes):
                    boxes = res.boxes.xyxy.cpu().numpy()
                    confs = res.boxes.conf.cpu().numpy()
                    idx = int(np.argmax(confs))
                    x1, y1, x2, y2 = boxes[idx]
                    x, y, w, h = map(int, [x1, y1, x2 - x1, y2 - y1])
                    tracker = create_tracker()
                    tracker.init(frame, (x, y, w, h))
                    has_track = True
            except Exception as e:
                print("Tracker init (YOLO) failed:", e)
        elif key == ord('r'):
            try:
                roi = cv2.selectROI("Screen (preview)", frame, showCrosshair=False, fromCenter=False)
                if roi != (0, 0, 0, 0):
                    tracker = create_tracker()
                    tracker.init(frame, roi)
                    has_track = True
            except Exception as e:
                print("ROI selection failed:", e)

out.release()
cv2.destroyAllWindows()
