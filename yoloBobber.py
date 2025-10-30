from ultralytics import YOLO
from pathlib import Path
import torch, os

DATA = r"C:\Users\adria\Documents\FishingBot\data.yaml"
PROJECT = r"C:\Users\adria\Documents\FishingBot\runs"
NAME = "bobber_train"

BATCH = -1          # AutoBatch
WORKERS = 8  # mehr Loader-Parallelität

CANDIDATE_SIZES = [1280, 1152, 1024, 960, 896, 832, 768, 640]

def choose_imgsz(model, device):
    for s in CANDIDATE_SIZES:
        try:
            # kurzer Dry‑Run mit 1 Epoch, um OOM zu testen
            model.train(data=DATA, epochs=1, imgsz=s, batch=-1, device=device,
                        workers=WORKERS, cache=True, project=PROJECT, name=f"{NAME}_dryrun",
                        exist_ok=True, verbose=False)
            return s
        except RuntimeError as e:
            if "out of memory" in str(e).lower():
                if device != "cpu":
                    torch.cuda.empty_cache()
                continue
            raise
    return 640

def main():
    device = 0 if torch.cuda.is_available() else "cpu"
    print("Device:", ("cuda:0 " + torch.cuda.get_device_name(0)) if device != "cpu" else "cpu")
    torch.backends.cudnn.benchmark = True  # schnellere Conv-Auswahl bei fixer Bildgröße

    model = YOLO("yolov8n.pt")
    imgsz = 1024  # direkt probieren, oder:
    # imgsz = choose_imgsz(model, device)
    print(f"Using imgsz={imgsz}")

    results = model.train(
        data=DATA,
        epochs=3000,
        imgsz=imgsz,           # optional 800/960 für mehr GPU-Last
        batch=BATCH,
        device=device,     # set to 0 to force GPU
        workers=WORKERS,     # statt 0
        cache=True,          # Bilder im RAM/Cache halten
        patience=30,
        save_period=10,
        project=PROJECT,
        name=NAME,
        exist_ok=True,
    )

    best = Path(results.save_dir) / "weights" / "best.pt"
    model = YOLO(str(best))
    model.val(data=DATA, device=device, workers=WORKERS)

    preds = model.predict(source="test/", conf=0.25, save=True, device=device)
    for r in preds:
        r.show()

if __name__ == "__main__":
    main()

