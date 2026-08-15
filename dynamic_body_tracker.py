import os
import sys
import json
import cv2
import numpy as np
import subprocess
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
from scipy.signal import savgol_filter
from ultralytics import YOLO

_yolo_model = None

def get_yolo_model():
    global _yolo_model
    if _yolo_model is None:
        _yolo_model = YOLO('yolov8n.pt')
    return _yolo_model

def get_video_info(video_path):
    cmd = [
        "ffprobe", "-v", "quiet", "-print_format", "json",
        "-show_streams", "-show_format", str(video_path)
    ]
    res = subprocess.check_output(cmd)
    data = json.loads(res)
    w, h, fps = 1280, 720, 30.0
    for s in data.get("streams", []):
        if s.get("codec_type") == "video":
            w = int(s.get("width", 1280))
            h = int(s.get("height", 720))
            r_str = s.get("r_frame_rate", "30/1")
            if "/" in r_str:
                num, den = r_str.split("/")
                fps = float(num) / float(den) if float(den) > 0 else 30.0
            else:
                fps = float(r_str)
            break
    return w, h, fps

def generate_cutout_title_mask(title_text, output_png_path, video_w=1080, video_h=1920):
    import re
    clean_title = re.sub(r'[^\w\s\-\,\.\!\?]', '', title_text).strip().upper()
    if not clean_title:
        clean_title = "CUIDADO COM AS SUAS ATITUDES"

    words = clean_title.split()
    lines = []
    curr = []
    for w in words:
        curr.append(w)
        if len(" ".join(curr)) > 14:
            lines.append(" ".join(curr[:-1]))
            curr = [w]
    if curr:
        lines.append(" ".join(curr))

    mask = Image.new("RGBA", (video_w, video_h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(mask)

    font_path = "ariblk.ttf" if os.path.exists("C:\\Windows\\Fonts\\ariblk.ttf") else "arial.ttf"
    try:
        font = ImageFont.truetype(font_path, 48)
    except Exception:
        font = ImageFont.load_default()

    line_bboxes = [draw.textbbox((0, 0), l, font=font) for l in lines]
    line_widths = [b[2] - b[0] for b in line_bboxes]
    line_heights = [b[3] - b[1] for b in line_bboxes]

    max_w = max(line_widths) if line_widths else 400
    total_h = sum(line_heights) + (len(lines) - 1) * 16

    box_w = min(800, max_w + 70)
    box_h = total_h + 50

    bx1 = (video_w - box_w) // 2
    by1 = (video_h - box_h) // 2  # 50% Vertical Center
    bx2 = bx1 + box_w
    by2 = by1 + box_h

    draw.rounded_rectangle([bx1, by1, bx2, by2], radius=22, fill=(255, 255, 255, 255))

    curr_y = by1 + 25
    for idx, l in enumerate(lines):
        lw = line_widths[idx]
        lh = line_heights[idx]
        lx = (video_w - lw) // 2
        draw.text((lx, curr_y), l, font=font, fill=(0, 0, 0, 0))
        curr_y += lh + 16

    mask.save(output_png_path)
    return output_png_path

def track_speaker_trajectory(video_path, start_time_sec, duration_sec, sample_stride=2):
    """
    HIGH-PRECISION RESPONSIVE AI BODY TRACKER (YOLOv8):
    1. Tracks primary preacher body with high responsiveness (no artificial speed caps).
    2. Keeps preacher centered 100% in 9:16 frame at all times.
    3. Savitzky-Golay Gimbal Filter provides cinema fluid-head stabilization.
    """
    model = get_yolo_model()
    in_w, in_h, fps = get_video_info(video_path)
    crop_w = int(round(in_h * 9.0 / 16.0))
    max_crop_x = max(0, in_w - crop_w)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        default_x = max_crop_x // 2
        return np.full(int(round(duration_sec * fps)), default_x)

    start_frame = int(round(start_time_sec * fps))
    total_clip_frames = int(round(duration_sec * fps))
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

    tracked_cx = in_w / 2.0
    last_known_pastor_cx = in_w / 2.0
    trajectory_crop_x = []

    # First pass: locate preacher in initial frame
    first_ret, first_frame = cap.read()
    if first_ret:
        results = model(first_frame, classes=[0], verbose=False)
        boxes = results[0].boxes
        if len(boxes) > 0:
            best_b = max(boxes, key=lambda b: (b.xyxy[0][2]-b.xyxy[0][0]) * (b.xyxy[0][3]-b.xyxy[0][1]))
            xy = best_b.xyxy[0].cpu().numpy()
            tracked_cx = float((xy[0] + xy[2]) / 2.0)
            last_known_pastor_cx = tracked_cx

    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    velocity_cx = 0.0

    for f_idx in range(total_clip_frames):
        ret, frame = cap.read()
        if not ret:
            break

        if f_idx % sample_stride == 0:
            results = model(frame, classes=[0], verbose=False)
            boxes = results[0].boxes
            
            detected_pastor_cx = None

            if len(boxes) > 0:
                person_candidates = []
                for b in boxes:
                    xy = b.xyxy[0].cpu().numpy()
                    cx = float((xy[0] + xy[2]) / 2.0)
                    area = float((xy[2] - xy[0]) * (xy[3] - xy[1]))
                    dist = abs(cx - tracked_cx)
                    
                    # Filter candidates: primary preacher has large bounding box area (> 15000)
                    if area > 15000.0:
                        score = area / (1.0 + dist * 0.8)
                        person_candidates.append((cx, score, dist))

                if person_candidates:
                    # Pick closest/largest preacher candidate
                    detected_pastor_cx = max(person_candidates, key=lambda p: p[1])[0]

            if detected_pastor_cx is not None:
                # Responsive tracking update (no artificial cap)
                velocity_cx = 0.35 * (detected_pastor_cx - tracked_cx)
                tracked_cx += velocity_cx
                last_known_pastor_cx = tracked_cx
            else:
                # Smooth hold on preacher's last known position
                velocity_cx *= 0.85
                if abs(velocity_cx) < 0.2:
                    velocity_cx = 0.0
                    tracked_cx = 0.90 * tracked_cx + 0.10 * last_known_pastor_cx
                else:
                    tracked_cx += velocity_cx
        else:
            tracked_cx += velocity_cx

        crop_x = tracked_cx - crop_w / 2.0
        crop_x = max(0, min(max_crop_x, crop_x))
        trajectory_crop_x.append(crop_x)

    cap.release()

    if not trajectory_crop_x:
        default_x = max_crop_x // 2
        return np.full(total_clip_frames, default_x)

    raw_crop_x = np.array(trajectory_crop_x, dtype=float)

    # Savitzky-Golay Gimbal Filter
    window_length = int(fps * 1.5)
    if window_length % 2 == 0:
        window_length += 1
    if window_length > len(raw_crop_x):
        window_length = len(raw_crop_x) if len(raw_crop_x) % 2 != 0 else len(raw_crop_x) - 1

    if window_length > 5:
        smoothed_x = savgol_filter(raw_crop_x, window_length=window_length, polyorder=3)
    else:
        smoothed_x = raw_crop_x

    smoothed_int = np.clip(smoothed_x, 0, max_crop_x).astype(int)
    return smoothed_int

def generate_sendcmd_file(crop_x_trajectory, fps, sendcmd_path):
    lines = []
    for f_idx, x_val in enumerate(crop_x_trajectory):
        t_sec = f_idx / fps
        lines.append(f"{t_sec:.3f} crop x {int(x_val)};")

    with open(sendcmd_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    return sendcmd_path

def generate_animated_green_ass(clip_segments, clip_start_time, ass_output_path):
    header = """[Script Info]
Title: OpusClip Fixed Vertical Subtitles
ScriptType: v4.00+
WrapStyle: 0
ScaledBorderAndShadow: yes
YCbCr Matrix: TV.601
PlayResX: 1080
PlayResY: 1920

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: OpusClipGreen,Arial Black,70,&H00FFFFFF,&H0000FF00,&H00000000,&H90000000,-1,0,0,0,100,100,0,0,1,5,2,2,40,40,260,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    dialogue_raw = []
    dialogue_events = []

    for seg in clip_segments:
        words = seg.get("words", [])
        if not words:
            continue
            
        chunk_size = 4
        for k in range(0, len(words), chunk_size):
            chunk = words[k:k+chunk_size]
            phrase_start = max(0, chunk[0]["start"] - clip_start_time)
            
            for active_idx, active_word in enumerate(chunk):
                w_start = max(0, active_word["start"] - clip_start_time)
                if active_idx < len(chunk) - 1:
                    w_end = max(w_start + 0.15, chunk[active_idx+1]["start"] - clip_start_time)
                else:
                    w_end = max(w_start + 0.15, active_word["end"] - clip_start_time)
                
                formatted_words = []
                for idx, w in enumerate(chunk):
                    word_clean = w["word"].upper().strip()
                    if idx == active_idx:
                        formatted_words.append(r"{\c&H00FF00&\fscx130\fscy130}" + word_clean + r"{\rOpusClipGreen}")
                    else:
                        formatted_words.append(r"{\c&H00FFFFFF&\fscx100\fscy100}" + word_clean)
                
                if len(chunk) >= 3:
                    mid = (len(chunk) + 1) // 2
                    line1 = " ".join(formatted_words[:mid])
                    line2 = " ".join(formatted_words[mid:])
                    phrase_text = f"{line1}\\N{line2}"
                else:
                    line1 = " ".join(formatted_words)
                    line2 = " "
                    phrase_text = f"{line1}\\N{line2}"
                
                pos_tag = r"{\pos(540,1620)}"
                full_text = pos_tag + phrase_text
                dialogue_raw.append({"start": w_start, "end": w_end, "text": full_text})

    # Sort events by start time
    dialogue_raw.sort(key=lambda e: e["start"])

    # Strict overlap resolution: event i end_time can NEVER exceed event i+1 start_time
    for i in range(len(dialogue_raw) - 1):
        if dialogue_raw[i]["end"] > dialogue_raw[i+1]["start"]:
            dialogue_raw[i]["end"] = dialogue_raw[i+1]["start"]

    def to_ass_ts(sec):
        h = int(sec // 3600)
        m = int((sec % 3600) // 60)
        s = int(sec % 60)
        cs = int(round((sec - int(sec)) * 100))
        return f"{h:d}:{m:02d}:{s:02d}.{cs:02d}"

    for ev in dialogue_raw:
        if ev["end"] <= ev["start"]:
            ev["end"] = ev["start"] + 0.10
        start_str = to_ass_ts(ev["start"])
        end_str = to_ass_ts(ev["end"])
        dialogue_events.append(f"Dialogue: 0,{start_str},{end_str},OpusClipGreen,,0,0,0,,{ev['text']}")

    with open(ass_output_path, "w", encoding="utf-8") as f:
        f.write(header)
        f.write("\n".join(dialogue_events))
        f.write("\n")

    return ass_output_path

def render_dynamic_body_tracked_clip(video_path, start_time, duration, title_text, ass_path, output_path):
    in_w, in_h, fps = get_video_info(video_path)
    crop_w = int(round(in_h * 9.0 / 16.0))

    crop_x_trajectory = track_speaker_trajectory(video_path, start_time, duration)

    sendcmd_file = output_path.with_suffix(".cmd.txt")
    generate_sendcmd_file(crop_x_trajectory, fps, sendcmd_file)

    title_png_path = output_path.with_suffix(".title.png")
    generate_cutout_title_mask(title_text, title_png_path)

    sendcmd_escaped = str(sendcmd_file).replace("\\", "/").replace(":", "\\:")
    ass_escaped = str(ass_path).replace("\\", "/").replace(":", "\\:")
    png_escaped = str(title_png_path).replace("\\", "/").replace(":", "\\:")

    filter_graph = (
        f"[0:v]sendcmd=f='{sendcmd_escaped}',crop=w={crop_w}:h={in_h}:x=0:y=0,scale=1080:1920[v_scaled];"
        f"[1:v]format=rgba[title_mask];"
        f"[v_scaled][title_mask]overlay=x=0:y=0:enable='between(t,0,3.5)'[v_titled];"
        f"[v_titled]subtitles='{ass_escaped}'[v_final]"
    )

    cmd = [
        "ffmpeg", "-y",
        "-ss", str(start_time),
        "-t", str(duration),
        "-i", str(video_path),
        "-i", str(title_png_path),
        "-filter_complex", filter_graph,
        "-map", "[v_final]",
        "-map", "0:a",
        "-c:v", "h264_nvenc", "-preset", "p4", "-cq", "20", "-b:v", "6M",
        "-c:a", "aac", "-b:a", "192k",
        str(output_path)
    ]

    try:
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        print(f"[+] Vídeo com YOLOv8 Responsivo de Alta Precisão renderizado (NVENC): {output_path.name}")
    except Exception as e:
        cmd[cmd.index("h264_nvenc")] = "libx264"
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        print(f"[+] Vídeo renderizado (CPU): {output_path.name}")

    if sendcmd_file.exists():
        sendcmd_file.unlink()
    if title_png_path.exists():
        title_png_path.unlink()

    return output_path
