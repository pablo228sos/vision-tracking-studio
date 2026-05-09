import os
import math
import json
import shutil
import tempfile
import subprocess
from pathlib import Path
from typing import Dict, List, Tuple, Any

import cv2
import numpy as np
import streamlit as st

# Optional import. The app still opens without ultralytics until YOLO tools are used.
try:
    from ultralytics import YOLO
except Exception:
    YOLO = None

APP_TITLE = "Vision Tracking Studio"
WORKSPACE = Path("workspace")
INPUTS = WORKSPACE / "inputs"
OUTPUTS = WORKSPACE / "outputs"
DATASETS = WORKSPACE / "datasets"
FRAMES = WORKSPACE / "frames"
MODELS = WORKSPACE / "models"
for p in [WORKSPACE, INPUTS, OUTPUTS, DATASETS, FRAMES, MODELS]:
    p.mkdir(parents=True, exist_ok=True)

PRETRAINED_YOLO = {
    "YOLO11 Nano - fastest, draft quality": "yolo11n.pt",
    "YOLO11 Small - better balance": "yolo11s.pt",
    "YOLO11 Medium - stronger, slower": "yolo11m.pt",
    "YOLOv8 Nano - older, fast fallback": "yolov8n.pt",
    "YOLOv8 Small - older, stronger fallback": "yolov8s.pt",
}

COCO_HELP = "person, bicycle, car, motorcycle, airplane, bus, train, truck, boat, bird, cat, dog, horse, sheep, cow, etc. If unsure, leave class empty and preview all detections."

# -----------------------------
# Generic helpers
# -----------------------------

def clamp(v, lo, hi):
    return max(lo, min(hi, v))


def distance(a, b):
    return math.hypot(float(a[0]) - float(b[0]), float(a[1]) - float(b[1]))


def ffmpeg_exists():
    return shutil.which("ffmpeg") is not None


def draw_text(frame, text, x, y, color=(245, 245, 245), scale=0.28, thickness=1):
    h, w = frame.shape[:2]
    x = int(clamp(x, 2, w - 2))
    y = int(clamp(y, 12, h - 2))
    cv2.putText(frame, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA)


def run_cmd(cmd: List[str]) -> str:
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
    lines = []
    box = st.empty()
    for line in p.stdout:
        lines.append(line.rstrip())
        box.code("\n".join(lines[-25:]))
    p.wait()
    if p.returncode != 0:
        raise RuntimeError("Command failed with exit code " + str(p.returncode))
    return "\n".join(lines)


def mux_audio(temp_video: Path, input_video: Path, output_video: Path, crf: int, preset: str):
    if not ffmpeg_exists():
        shutil.copy2(temp_video, output_video)
        return
    cmd = [
        "ffmpeg", "-y",
        "-i", str(temp_video),
        "-i", str(input_video),
        "-map", "0:v:0",
        "-map", "1:a?",
        "-c:v", "libx264",
        "-preset", preset,
        "-crf", str(crf),
        "-pix_fmt", "yuv420p",
        "-c:a", "aac",
        "-b:a", "192k",
        "-shortest",
        str(output_video),
    ]
    run_cmd(cmd)


def save_uploaded_video(uploaded) -> Path:
    if uploaded is None:
        return None
    suffix = Path(uploaded.name).suffix or ".mp4"
    out = INPUTS / (Path(uploaded.name).stem.replace(" ", "_") + suffix)
    with open(out, "wb") as f:
        f.write(uploaded.getbuffer())
    return out


def video_info(path: Path) -> Dict[str, Any]:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError("Cannot open video")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    return {"fps": fps, "width": w, "height": h, "frames": n, "duration": n / fps if fps else 0}


def preview_frame(path: Path, second: float = 0.0):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return None
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(second * fps))
    ok, frame = cap.read()
    cap.release()
    if not ok:
        return None
    return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

# -----------------------------
# Trackers and detection modes
# -----------------------------

class PointTracker:
    def __init__(self, match_distance=28, memory=2):
        self.tracks = {}
        self.next_id = 1
        self.match_distance = match_distance
        self.memory = memory

    def update(self, detections):
        for tid in self.tracks:
            self.tracks[tid]["seen"] = False
        pairs = []
        for di, det in enumerate(detections):
            for tid, tr in self.tracks.items():
                d = distance((det["x"], det["y"]), (tr["x"], tr["y"]))
                if d <= self.match_distance:
                    pairs.append((d - det.get("score", 0) * 0.001, tid, di))
        pairs.sort(key=lambda x: x[0])
        used_t, used_d = set(), set()
        for _, tid, di in pairs:
            if tid in used_t or di in used_d:
                continue
            det = detections[di]
            old = self.tracks[tid]
            self.tracks[tid] = {**det, "id": tid, "vx": det["x"] - old["x"], "vy": det["y"] - old["y"], "missed": 0, "seen": True}
            used_t.add(tid); used_d.add(di)
        for di, det in enumerate(detections):
            if di in used_d:
                continue
            tid = self.next_id; self.next_id += 1
            self.tracks[tid] = {**det, "id": tid, "vx": 0.0, "vy": 0.0, "missed": 0, "seen": True}
        delete = []
        for tid, tr in self.tracks.items():
            if not tr["seen"]:
                tr["missed"] += 1
            if tr["missed"] > self.memory:
                delete.append(tid)
        for tid in delete:
            del self.tracks[tid]
        visible = [t for t in self.tracks.values() if t["seen"]]
        visible.sort(key=lambda t: (t.get("score", 0), t.get("luma", 0)), reverse=True)
        return visible


def bright_detections(frame, threshold, white_threshold, saturation, max_points, density, split_step):
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    val = hsv[:, :, 2]
    sat = hsv[:, :, 1]
    mask = cv2.bitwise_or(((val >= threshold) & (sat >= saturation)).astype(np.uint8) * 255, (val >= white_threshold).astype(np.uint8) * 255)
    mask = cv2.dilate(mask, np.ones((2, 2), np.uint8), iterations=1)
    candidates = []
    blur = cv2.GaussianBlur(val, (3, 3), 0)
    local_max = cv2.dilate(blur, np.ones((5, 5), np.uint8))
    ys, xs = np.where((blur == local_max) & (mask > 0) & (blur >= threshold))
    for x, y in zip(xs, ys):
        v = int(val[y, x]); s = int(sat[y, x])
        candidates.append({"x": float(x), "y": float(y), "score": float(v) + float(s) * 0.35, "luma": float(v) / 255.0, "area_hint": 4})
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, 8)
    h, w = mask.shape[:2]
    for i in range(1, num_labels):
        x, y, bw, bh, area = stats[i]
        if area < 2:
            continue
        if area < 55:
            cx, cy = centroids[i]
            cx_i = int(clamp(cx, 0, w - 1)); cy_i = int(clamp(cy, 0, h - 1))
            v = int(val[cy_i, cx_i])
            candidates.append({"x": float(cx), "y": float(cy), "score": float(v) + area * 1.8, "luma": float(v) / 255.0, "area_hint": int(area)})
        else:
            for yy in range(int(y), int(y + bh), int(split_step)):
                for xx in range(int(x), int(x + bw), int(split_step)):
                    if 0 <= xx < w and 0 <= yy < h and labels[yy, xx] == i and val[yy, xx] >= threshold:
                        v = int(val[yy, xx])
                        candidates.append({"x": float(xx), "y": float(yy), "score": float(v) + min(int(area), 300) * 0.15, "luma": float(v) / 255.0, "area_hint": int(min(area, 60))})
    candidates.sort(key=lambda c: c["score"], reverse=True)
    selected = []
    for c in candidates:
        if all(distance((c["x"], c["y"]), (s["x"], s["y"])) >= density for s in selected):
            selected.append(c)
        if len(selected) >= max_points:
            break
    return selected


def dark_detections(frame, bg, min_area, max_area, dark_level, max_aspect=6.0):
    fg = bg.apply(frame)
    _, fg = cv2.threshold(fg, 200, 255, cv2.THRESH_BINARY)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    dark = (gray < dark_level).astype(np.uint8) * 255
    mask = cv2.bitwise_and(fg, dark)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    mask = cv2.dilate(mask, np.ones((2, 2), np.uint8), iterations=1)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < min_area or area > max_area:
            continue
        x, y, bw, bh = cv2.boundingRect(cnt)
        if bw <= 1 or bh <= 1:
            continue
        aspect = max(bw / max(1, bh), bh / max(1, bw))
        if aspect > max_aspect:
            continue
        out.append({"x": x + bw / 2.0, "y": y + bh / 2.0, "score": float(area), "luma": 1.0, "area_hint": int(area), "box": (x, y, x + bw, y + bh)})
    out.sort(key=lambda d: d["score"], reverse=True)
    return out


def draw_tracks(frame, tracks, labels, prefix, box_thickness=1):
    h, w = frame.shape[:2]
    white, soft, dim = (245, 245, 245), (205, 205, 205), (140, 140, 140)
    for i, tr in enumerate(tracks):
        labeled = i < labels
        x = int(tr["x"]); y = int(tr["y"])
        if "box" in tr:
            x1, y1, x2, y2 = tr["box"]
            x1 = int(clamp(x1 - 2, 0, w - 1)); y1 = int(clamp(y1 - 2, 0, h - 1)); x2 = int(clamp(x2 + 2, 0, w - 1)); y2 = int(clamp(y2 + 2, 0, h - 1))
        else:
            s = int(clamp(3 + tr.get("luma", 0.8) * 6 + math.sqrt(max(1, tr.get("area_hint", 4))) * 0.35, 4, 16))
            x1 = int(clamp(x - s, 0, w - 1)); y1 = int(clamp(y - s, 0, h - 1)); x2 = int(clamp(x + s, 0, w - 1)); y2 = int(clamp(y + s, 0, h - 1))
        color = white if labeled else soft
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, box_thickness)
        if labeled:
            label_x = x2 + 7; label_y = y1 - 2
            if label_x > w - 145: label_x = x1 - 130
            if label_y < 18: label_y = y2 + 16
            label_x = int(clamp(label_x, 4, w - 140)); label_y = int(clamp(label_y, 18, h - 35))
            cv2.line(frame, (x2, y1), (label_x, label_y - 7), dim, 1)
            speed = math.hypot(tr.get("vx", 0), tr.get("vy", 0))
            draw_text(frame, f"{prefix}-{int(tr['id']):04d}", label_x, label_y, white, 0.26)
            draw_text(frame, f"X:{x} Y:{y}", label_x, label_y + 11, soft, 0.22)
            draw_text(frame, f"V:{speed:.1f}", label_x, label_y + 22, soft, 0.22)


def process_light(input_path, out_path, cfg):
    cap = cv2.VideoCapture(str(input_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)); h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)); n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    temp = OUTPUTS / (Path(out_path).stem + "_temp.mp4")
    writer = cv2.VideoWriter(str(temp), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    tracker = PointTracker(cfg["id_distance"], cfg["memory"])
    progress = st.progress(0)
    status = st.empty()
    idx = 0
    while True:
        ok, frame = cap.read()
        if not ok: break
        dets = bright_detections(frame, cfg["threshold"], cfg["white_threshold"], cfg["saturation"], cfg["max_points"], cfg["density"], cfg["split_step"])
        tracks = tracker.update(dets)
        output = frame.copy()
        draw_tracks(output, tracks, cfg["labels"], "PT", cfg["box"])
        writer.write(output)
        idx += 1
        if idx % 15 == 0:
            progress.progress(min(1.0, idx / max(1, n)))
            status.info(f"Обработка: {idx}/{n} кадров")
    cap.release(); writer.release()
    mux_audio(temp, input_path, out_path, cfg["crf"], cfg["preset"])
    progress.progress(1.0)
    return out_path


def process_dark(input_path, out_path, cfg):
    cap = cv2.VideoCapture(str(input_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)); h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)); n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    temp = OUTPUTS / (Path(out_path).stem + "_temp.mp4")
    writer = cv2.VideoWriter(str(temp), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    bg = cv2.createBackgroundSubtractorMOG2(history=cfg["history"], varThreshold=cfg["motion"], detectShadows=False)
    tracker = PointTracker(cfg["id_distance"], cfg["memory"])
    progress = st.progress(0)
    status = st.empty()
    idx = 0
    while True:
        ok, frame = cap.read()
        if not ok: break
        dets = dark_detections(frame, bg, cfg["min_area"], cfg["max_area"], cfg["dark_level"])
        tracks = tracker.update(dets)[:cfg["max_points"]]
        output = frame.copy()
        draw_tracks(output, tracks, cfg["labels"], "BD", cfg["box"])
        writer.write(output)
        idx += 1
        if idx % 15 == 0:
            progress.progress(min(1.0, idx / max(1, n)))
            status.info(f"Обработка: {idx}/{n} кадров")
    cap.release(); writer.release()
    mux_audio(temp, input_path, out_path, cfg["crf"], cfg["preset"])
    progress.progress(1.0)
    return out_path


def process_yolo(input_path, out_path, cfg):
    if YOLO is None:
        raise RuntimeError("Ultralytics не установлен. Установи: pip install ultralytics")
    model = YOLO(cfg["model"])
    target = cfg["target"].strip().lower()
    cap = cv2.VideoCapture(str(input_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)); h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)); n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    temp = OUTPUTS / (Path(out_path).stem + "_temp.mp4")
    writer = cv2.VideoWriter(str(temp), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    progress = st.progress(0); status = st.empty(); idx = 0
    while True:
        ok, frame = cap.read()
        if not ok: break
        res = model.track(frame, persist=True, tracker=cfg["tracker"], conf=cfg["confidence"], imgsz=cfg["imgsz"], verbose=False)[0]
        dets = []
        if res.boxes is not None:
            for box in res.boxes:
                cls_id = int(box.cls[0]); cls_name = res.names.get(cls_id, str(cls_id)).lower()
                if target and cls_name != target: continue
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy(); conf = float(box.conf[0])
                track_id = int(box.id[0]) if box.id is not None else len(dets) + 1
                dets.append({"id": track_id, "x": (x1+x2)/2, "y": (y1+y2)/2, "score": conf, "box": (x1,y1,x2,y2), "vx": 0, "vy": 0})
        dets.sort(key=lambda d: d["score"], reverse=True); dets = dets[:cfg["max_points"]]
        output = frame.copy(); draw_tracks(output, dets, cfg["labels"], "YO", cfg["box"])
        writer.write(output)
        idx += 1
        if idx % 10 == 0:
            progress.progress(min(1.0, idx / max(1,n))); status.info(f"Обработка: {idx}/{n} кадров")
    cap.release(); writer.release()
    mux_audio(temp, input_path, out_path, cfg["crf"], cfg["preset"])
    progress.progress(1.0)
    return out_path

# -----------------------------
# Training tools
# -----------------------------

def extract_frames(video_path, out_dir, every_n, max_frames):
    out_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video_path))
    idx = 0; saved = 0
    progress = st.progress(0); n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    while True:
        ok, frame = cap.read()
        if not ok: break
        if idx % every_n == 0:
            cv2.imwrite(str(out_dir / f"frame_{saved:05d}.jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
            saved += 1
            if max_frames and saved >= max_frames: break
        idx += 1
        if idx % 100 == 0: progress.progress(min(1.0, idx / n))
    cap.release(); progress.progress(1.0)
    return saved


def launch_basic_labeler(image_dir: Path, raw_dir: Path, class_name: str):
    # Minimal local OpenCV labeler. It opens a separate window.
    labels = raw_dir / "labels"; images = raw_dir / "images"
    labels.mkdir(parents=True, exist_ok=True); images.mkdir(parents=True, exist_ok=True)
    paths = sorted(list(image_dir.glob("*.jpg")) + list(image_dir.glob("*.png")))
    if not paths:
        st.error("Нет кадров для разметки."); return
    state = {"boxes": [], "drawing": False, "start": None, "current": None}

    def save_yolo(path, img, boxes):
        shutil.copy2(path, images / path.name)
        h, w = img.shape[:2]
        lines = []
        for x1,y1,x2,y2 in boxes:
            x1,x2 = sorted([clamp(x1,0,w-1), clamp(x2,0,w-1)]); y1,y2 = sorted([clamp(y1,0,h-1), clamp(y2,0,h-1)])
            bw=x2-x1; bh=y2-y1
            if bw < 3 or bh < 3: continue
            cx=(x1+x2)/2/w; cy=(y1+y2)/2/h
            lines.append(f"0 {cx:.6f} {cy:.6f} {bw/w:.6f} {bh/h:.6f}")
        (labels / f"{path.stem}.txt").write_text("\n".join(lines), encoding="utf-8")

    def mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            state["drawing"] = True; state["start"] = (x,y); state["current"] = (x,y)
        elif event == cv2.EVENT_MOUSEMOVE and state["drawing"]:
            state["current"] = (x,y)
        elif event == cv2.EVENT_LBUTTONUP:
            state["drawing"] = False
            x1,y1 = state["start"]; x2,y2=x,y
            if abs(x2-x1)>3 and abs(y2-y1)>3: state["boxes"].append((x1,y1,x2,y2))

    cv2.namedWindow("Labeler", cv2.WINDOW_NORMAL); cv2.setMouseCallback("Labeler", mouse)
    i=0
    while 0 <= i < len(paths):
        path=paths[i]; img=cv2.imread(str(path)); state["boxes"]=[]
        while True:
            canvas=img.copy()
            for b in state["boxes"]:
                x1,y1,x2,y2=b; cv2.rectangle(canvas,(x1,y1),(x2,y2),(255,255,255),2); cv2.putText(canvas,class_name,(x1,max(18,y1-6)),cv2.FONT_HERSHEY_SIMPLEX,0.6,(255,255,255),1,cv2.LINE_AA)
            if state["drawing"] and state["start"] and state["current"]: cv2.rectangle(canvas,state["start"],state["current"],(180,180,180),1)
            cv2.rectangle(canvas,(0,0),(canvas.shape[1],56),(0,0,0),-1)
            cv2.putText(canvas,f"{i+1}/{len(paths)} boxes:{len(state['boxes'])} {path.name}",(10,22),cv2.FONT_HERSHEY_SIMPLEX,0.55,(255,255,255),1,cv2.LINE_AA)
            cv2.putText(canvas,"Drag=box | Enter/Space=save | u=undo | n=negative | b=back | q=quit",(10,46),cv2.FONT_HERSHEY_SIMPLEX,0.45,(220,220,220),1,cv2.LINE_AA)
            cv2.imshow("Labeler", canvas); key=cv2.waitKey(20)&0xFF
            if key in [13,32]: save_yolo(path,img,state["boxes"]); i+=1; break
            elif key == ord('u') and state["boxes"]: state["boxes"].pop()
            elif key == ord('n'): save_yolo(path,img,[]); i+=1; break
            elif key == ord('b'): i=max(0,i-1); break
            elif key == ord('q'): cv2.destroyAllWindows(); return
    cv2.destroyAllWindows()


def prepare_dataset(raw_dir: Path, dataset_dir: Path, class_name: str):
    import random
    img_dir = raw_dir / "images"; lbl_dir = raw_dir / "labels"
    paths = sorted(list(img_dir.glob("*.jpg")) + list(img_dir.glob("*.png")))
    if not paths: raise RuntimeError("Нет размеченных изображений")
    random.seed(42); random.shuffle(paths); split = max(1, int(len(paths)*0.85))
    train = paths[:split]; val = paths[split:] or paths[-1:]
    for part in ["train","val"]:
        (dataset_dir/"images"/part).mkdir(parents=True, exist_ok=True); (dataset_dir/"labels"/part).mkdir(parents=True, exist_ok=True)
    for items, part in [(train,"train"),(val,"val")]:
        for img in items:
            shutil.copy2(img, dataset_dir/"images"/part/img.name)
            src=lbl_dir/f"{img.stem}.txt"; dst=dataset_dir/"labels"/part/f"{img.stem}.txt"
            if src.exists(): shutil.copy2(src,dst)
            else: dst.write_text("",encoding="utf-8")
    yaml=f"""path: {dataset_dir.resolve().as_posix()}
train: images/train
val: images/val

names:
  0: {class_name}
"""
    (dataset_dir/"data.yaml").write_text(yaml,encoding="utf-8")
    return dataset_dir/"data.yaml"

# -----------------------------
# Streamlit UI
# -----------------------------

st.set_page_config(page_title=APP_TITLE, page_icon="🎥", layout="wide")
st.markdown("""
<style>
[data-testid="stAppViewContainer"] {background: linear-gradient(135deg, #070A12 0%, #0F172A 55%, #111827 100%);}
.block-container {padding-top: 1.4rem;}
.card {background: rgba(17,24,39,0.86); padding: 18px; border-radius: 18px; border: 1px solid rgba(255,255,255,0.08);}
.big-title {font-size: 38px; font-weight: 800; color: white; margin-bottom: 0px;}
.subtle {color: #9CA3AF; font-size: 15px;}
.mode-card {background: rgba(255,255,255,0.06); border-radius: 14px; padding: 12px;}
</style>
""", unsafe_allow_html=True)

st.markdown('<div class="big-title">Vision Tracking Studio</div>', unsafe_allow_html=True)
st.markdown('<div class="subtle">MVP v3: понятные режимы, пресеты, обучение своей модели и нормальная логика выбора.</div>', unsafe_allow_html=True)

with st.sidebar:
    st.header("1. Видео")
    uploaded = st.file_uploader("Загрузи видео", type=["mp4", "mov", "avi", "mkv", "webm"], help="Лучше короткий клип 10–40 секунд для теста. Потом можно длиннее.")
    if uploaded:
        st.session_state["input_video"] = save_uploaded_video(uploaded)
    input_video = st.session_state.get("input_video")
    if input_video:
        st.success(Path(input_video).name)
        info = video_info(Path(input_video))
        st.caption(f"{info['width']}×{info['height']} • {info['duration']:.1f}s • {info['fps']:.1f} FPS")
        output_name = st.text_input("Имя результата", value=Path(input_video).stem + "_tracked.mp4")
        output_path = OUTPUTS / output_name
    else:
        output_path = None
        st.info("Сначала загрузи видео.")

main_tab, train_tab, model_tab, guide_tab = st.tabs(["🎬 Создать видео", "🧠 Обучить свой объект", "📦 Модели", "❓ Как выбирать"])

with main_tab:
    st.subheader("2. Выбери задачу")
    col1, col2, col3 = st.columns(3)
    with col1:
        light_btn = st.button("✨ Светящиеся точки", use_container_width=True, help="Салюты, молнии, трассеры, искры, огни, фары, светлячки.")
    with col2:
        dark_btn = st.button("🐦 Тёмные точки", use_container_width=True, help="Птицы, силуэты и мелкие тёмные движущиеся объекты на светлом фоне.")
    with col3:
        yolo_btn = st.button("🎯 Модель / YOLO", use_container_width=True, help="Готовые объекты или твоя обученная модель .pt.")
    if light_btn: st.session_state["mode"] = "light"
    if dark_btn: st.session_state["mode"] = "dark"
    if yolo_btn: st.session_state["mode"] = "yolo"
    mode = st.session_state.get("mode", "light")

    st.divider()
    st.subheader("3. Пресет")
    if mode == "light":
        preset = st.selectbox("Выбери старт", ["Салюты / искры", "Молнии", "Трассеры / летящие огни", "Ночной город / фары", "Чистый строгий режим"], help="Пресет сам выставляет стартовые значения. Потом можно докрутить точность ниже.")
        strict = st.toggle("Меньше мусора", value=False, help="Не отдельный пресет, а общий переключатель. Делает детекцию строже и чище, но может пропускать слабые точки.")
        defaults = {
            "Салюты / искры": dict(threshold=175, white_threshold=220, saturation=25, max_points=650, density=8, split_step=12),
            "Молнии": dict(threshold=205, white_threshold=230, saturation=10, max_points=450, density=10, split_step=14),
            "Трассеры / летящие огни": dict(threshold=165, white_threshold=215, saturation=20, max_points=800, density=6, split_step=10),
            "Ночной город / фары": dict(threshold=190, white_threshold=235, saturation=20, max_points=360, density=12, split_step=16),
            "Чистый строгий режим": dict(threshold=210, white_threshold=240, saturation=35, max_points=260, density=13, split_step=18),
        }[preset]
        if strict:
            defaults["threshold"] += 20; defaults["white_threshold"] += 10; defaults["max_points"] = int(defaults["max_points"] * 0.55); defaults["density"] += 4
        st.info("Логика: яркая точка = квадрат. Это лучший режим для салютов, молний, трассеров и всех световых частиц.")
        a,b,c = st.columns(3)
        with a:
            threshold = st.slider("Чувствительность к свету", 120, 245, defaults["threshold"], help="Меньше = больше точек и больше риска мусора. Больше = чище, но может пропускать слабые искры.")
            white_threshold = st.slider("Белые вспышки", 170, 255, defaults["white_threshold"], help="Отдельный порог для белых/пересвеченных точек.")
            saturation = st.slider("Минимальная цветность", 0, 100, defaults["saturation"], help="Нужно для цветных огней. Для белых вспышек работает отдельный порог.")
        with b:
            max_points = st.slider("Максимум квадратов", 50, 1200, defaults["max_points"], help="Сколько точек максимум рисовать в одном кадре.")
            density = st.slider("Плотность квадратов", 4, 25, defaults["density"], help="Меньше = квадраты плотнее. Больше = чище и меньше наложений.")
            split_step = st.slider("Разбивать большие вспышки", 6, 30, defaults["split_step"], help="Если салют слипся в пятно, параметр разбивает его на сетку маленьких точек.")
        with c:
            labels = st.slider("Сколько подписей", 0, 60, 18, help="Подписи только у главных точек. Остальные будут просто квадратами.")
            id_distance = st.slider("Стабильность ID", 8, 80, 24, help="Насколько далеко точка может сместиться и сохранить ID.")
            memory = st.slider("Память ID", 0, 8, 2, help="ID хранится пару кадров, но пропавшая точка не рисуется. Нужна для меньшего скачка ID.")
        cfg = dict(threshold=threshold, white_threshold=white_threshold, saturation=saturation, max_points=max_points, density=density, split_step=split_step, labels=labels, id_distance=id_distance, memory=memory, box=1, crf=16, preset="medium")
    elif mode == "dark":
        strict = st.toggle("Меньше мусора", value=False, help="Повышает минимальный размер объекта и снижает чувствительность. Полезно, если ловит фон/облака/деревья.")
        st.info("Логика: движущаяся тёмная точка = объект. Это режим для птиц, если готовый YOLO их не видит.")
        if strict:
            d = dict(min_area=18, max_area=700, dark_level=115, motion=30, history=700, max_points=60)
        else:
            d = dict(min_area=4, max_area=900, dark_level=150, motion=12, history=500, max_points=140)
        a,b,c = st.columns(3)
        with a:
            min_area = st.slider("Минимальный размер", 1, 80, d["min_area"], help="Меньше = ловит мелких птиц, но больше шума.")
            max_area = st.slider("Максимальный размер", 100, 5000, d["max_area"], help="Отсекает большие куски фона, ветки, облака.")
            dark_level = st.slider("Насколько объект тёмный", 40, 220, d["dark_level"], help="Больше = ловит более светлые объекты. Меньше = только очень тёмные точки.")
        with b:
            motion = st.slider("Чувствительность движения", 4, 60, d["motion"], help="Меньше = чувствительнее, но больше мусора. Больше = чище.")
            history = st.slider("Память фона", 50, 1500, d["history"], help="Как долго алгоритм запоминает фон. Больше полезно для стабильной камеры.")
            max_points = st.slider("Максимум объектов", 20, 300, d["max_points"], help="Сколько птиц максимум рисовать.")
        with c:
            labels = st.slider("Сколько подписей", 0, 60, 16, help="0 = только квадраты без текста.")
            id_distance = st.slider("Стабильность ID", 10, 120, 55, help="Больше = ID держится при быстром движении, но может путать соседние объекты.")
            memory = st.slider("Память ID", 0, 10, 3, help="Нужна, если объект пропадает на пару кадров.")
        cfg = dict(min_area=min_area, max_area=max_area, dark_level=dark_level, motion=motion, history=history, max_points=max_points, labels=labels, id_distance=id_distance, memory=memory, box=1, crf=16, preset="medium")
    else:
        st.info("YOLO подходит, когда объект достаточно большой и понятный модели. Для мелких птиц-точек часто лучше режим 'Тёмные точки' или обучение своей модели.")
        source = st.radio("Откуда модель?", ["Скачать готовую", "Загрузить мой best.pt", "Указать путь вручную"], horizontal=True)
        model_path = None
        if source == "Скачать готовую":
            choice = st.selectbox("Модель", list(PRETRAINED_YOLO.keys()), help="Nano быстрее, Small/Medium точнее, но медленнее.")
            model_path = PRETRAINED_YOLO[choice]
        elif source == "Загрузить мой best.pt":
            pt = st.file_uploader("Загрузи .pt модель", type=["pt"], help="Например runs/detect/your_model/weights/best.pt")
            if pt:
                model_path = MODELS / pt.name
                model_path.write_bytes(pt.getbuffer())
        else:
            model_path = st.text_input("Путь к .pt", value="runs/detect/custom/weights/best.pt")
        st.caption("Классы COCO: " + COCO_HELP)
        a,b,c = st.columns(3)
        with a:
            target = st.text_input("Что искать", value="", help="Напиши class name: bird, person, car. Пусто = показать все найденные объекты.")
            tracker = st.selectbox("Трекер", ["botsort.yaml", "bytetrack.yaml"], help="BoT-SORT часто стабильнее, ByteTrack иногда лучше для мелких/быстрых объектов.")
        with b:
            confidence = st.slider("Уверенность", 0.05, 0.80, 0.25, help="Меньше = больше объектов и больше мусора. Больше = чище, но пропуски.")
            imgsz = st.select_slider("Размер анализа", [640, 960, 1280, 1536], value=960, help="Больше = лучше для мелких объектов, но медленнее.")
        with c:
            max_points = st.slider("Максимум объектов", 10, 300, 80)
            labels = st.slider("Сколько подписей", 0, 80, 20)
        cfg = dict(model=str(model_path) if model_path else "yolo11n.pt", target=target, tracker=tracker, confidence=confidence, imgsz=imgsz, max_points=max_points, labels=labels, box=1, crf=16, preset="medium")

    if input_video:
        with st.expander("Превью кадра"):
            sec = st.slider("Секунда превью", 0.0, max(0.1, float(info["duration"])), 0.0)
            img = preview_frame(Path(input_video), sec)
            if img is not None: st.image(img, use_container_width=True)

    if st.button("🚀 Создать видео", type="primary", use_container_width=True, disabled=not bool(input_video)):
        if not output_path:
            st.error("Выбери output.")
        else:
            try:
                with st.spinner("Рендер идёт..."):
                    if mode == "light": result = process_light(Path(input_video), output_path, cfg)
                    elif mode == "dark": result = process_dark(Path(input_video), output_path, cfg)
                    else: result = process_yolo(Path(input_video), output_path, cfg)
                st.success(f"Готово: {result}")
                st.video(str(result))
                with open(result, "rb") as f:
                    st.download_button("Скачать результат", f, file_name=Path(result).name, mime="video/mp4")
            except Exception as e:
                st.error(str(e))

with train_tab:
    st.subheader("Обучить свою модель")
    st.markdown("Это отдельный понятный путь: **видео → кадры → разметка → датасет → обучение → best.pt → вкладка YOLO**.")
    if not st.session_state.get("input_video"):
        st.warning("Сначала загрузи видео в боковой панели.")
    class_name = st.text_input("Название объекта", value="object", help="Например flower_head, bird_dot, spark, bottle. Один класс = проще и лучше для старта.")
    c1,c2,c3 = st.columns(3)
    with c1:
        every_n = st.number_input("Брать каждый N-й кадр", min_value=1, max_value=100, value=10, help="Меньше = больше кадров. Для видео 30 FPS обычно 8–15 норм.")
    with c2:
        max_frames = st.number_input("Максимум кадров", min_value=10, max_value=2000, value=250)
    with c3:
        run_name = st.text_input("Имя обучения", value="custom_object_v1")
    raw_dir = DATASETS / f"{class_name}_raw"
    frames_dir = FRAMES / class_name
    dataset_dir = DATASETS / f"{class_name}_dataset"
    st.code(f"Кадры: {frames_dir}\nРазметка: {raw_dir}\nДатасет: {dataset_dir}")
    b1,b2,b3,b4 = st.columns(4)
    with b1:
        if st.button("1 Извлечь кадры", disabled=not bool(st.session_state.get("input_video"))):
            saved = extract_frames(Path(st.session_state["input_video"]), frames_dir, int(every_n), int(max_frames))
            st.success(f"Сохранено кадров: {saved}")
    with b2:
        if st.button("2 Разметить"):
            st.info("Откроется отдельное окно. Drag=box, Enter=save, n=negative, u=undo, q=quit.")
            launch_basic_labeler(frames_dir, raw_dir, class_name)
            st.success("Разметчик закрыт")
    with b3:
        if st.button("3 Собрать датасет"):
            yaml = prepare_dataset(raw_dir, dataset_dir, class_name)
            st.success(f"Готово: {yaml}")
    with b4:
        if st.button("4 Обучить YOLO"):
            if YOLO is None:
                st.error("Ultralytics не установлен: pip install ultralytics")
            else:
                yaml = dataset_dir / "data.yaml"
                if not yaml.exists(): st.error("Сначала собери датасет")
                else:
                    model = YOLO("yolo11n.pt")
                    model.train(data=str(yaml), epochs=60, imgsz=960, batch=4, name=run_name, workers=0)
                    st.success(f"Модель: runs/detect/{run_name}/weights/best.pt")

with model_tab:
    st.subheader("Модели: что это вообще значит")
    st.markdown("""
**YOLO** — это не одна кнопка. Это семейство моделей. Готовые модели знают обычные классы вроде `person`, `car`, `bird`, `dog`, но они могут плохо видеть редкие или маленькие объекты.

**Готовая модель** хороша для обычных объектов.  
**Своя модель** нужна, если объект нестандартный: твои цветы, конкретные птицы-точки, необычные искры, элементы кадра.

Рекомендуемый выбор:
- хочешь быстро проверить обычный объект → `YOLO11 Nano` или `YOLO11 Small`;
- объект мелкий → `imgsz 1280` и confidence ниже;
- модель не видит объект → вкладка **Обучить свой объект**.
""")
    st.table([
        {"Сценарий": "Салют / молния", "Лучший режим": "Светящиеся точки", "Почему": "Там важны яркие пиксели, не YOLO."},
        {"Сценарий": "Птицы как точки", "Лучший режим": "Тёмные точки или своя модель", "Почему": "Готовый YOLO часто не видит маленькие точки."},
        {"Сценарий": "Люди / машины / собаки", "Лучший режим": "YOLO", "Почему": "Это есть в готовых классах."},
        {"Сценарий": "Свои цветы / редкий объект", "Лучший режим": "Обучить свой объект", "Почему": "Нужно дать модели примеры именно твоего объекта."},
    ])

with guide_tab:
    st.subheader("Как выбирать режим")
    st.markdown("""
### Самая простая логика

**Светится?** → Светящиеся точки.  
**Тёмная точка движется на светлом фоне?** → Тёмные точки.  
**Обычный объект из реального мира?** → YOLO.  
**YOLO не видит?** → Обучи свою модель.

### Что делать, если результат плохой

Если **много мусора**:
- включи `Меньше мусора`;
- подними пороги;
- уменьши максимум объектов;
- увеличь плотность / минимальный размер.

Если **ловит мало**:
- снизь пороги;
- увеличь максимум объектов;
- уменьши минимальный размер;
- для YOLO снизь confidence или увеличь imgsz.

Если **YOLO вообще не видит объект**:
- это не обязательно твоя ошибка;
- готовая модель может просто не знать такой объект;
- нужно собрать датасет и обучить свою модель.
""")
