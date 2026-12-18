import os
import sys
import time
import queue
import base64
import tempfile
import threading
import subprocess
import traceback
from contextlib import contextmanager

try:
    import ml_dtypes  # noqa: F401
except Exception:
    print("Fixing ml_dtypes/NumPy C-API mismatch...", flush=True)
    subprocess.check_call([
        sys.executable, "-m", "pip", "install",
        "--no-cache-dir", "--force-reinstall", "--no-deps",
        "ml_dtypes==0.5.1",
    ])
    for mod in [k for k in list(sys.modules) if k == "ml_dtypes" or k.startswith("ml_dtypes.")]:
        del sys.modules[mod]

import cv2
import numpy as np
import requests
import onnxruntime as ort
import insightface
import runpod


# ------------------------------------------------------------
# Configuration
# ------------------------------------------------------------

MODEL_DIR = "/app/checkpoints"

OUTPUT_CRF = os.environ.get("OUTPUT_CRF", "20")
X264_PRESET = os.environ.get("X264_PRESET", "veryfast")

VALID_X264_PRESETS = {
    "ultrafast", "superfast", "veryfast", "faster", "fast",
    "medium", "slow", "slower", "veryslow",
}
if X264_PRESET not in VALID_X264_PRESETS:
    raise ValueError(f"Invalid X264_PRESET: {X264_PRESET}")

# 6.8 MB raw -> ~9.1 MB base64 (safely under RunPod /run's 10 MB cap)
MAX_OUTPUT_MB = float(os.environ.get("MAX_OUTPUT_MB", "6.8"))
MAX_OUTPUT_BYTES = int(MAX_OUTPUT_MB * 1024 * 1024)

ENHANCE_BLEND = float(os.environ.get("ENHANCE_BLEND", "0.25"))
MATCH_THRESHOLD = float(os.environ.get("MATCH_THRESHOLD", "0.40"))
DETECTION_THRESHOLD = float(os.environ.get("DETECTION_THRESHOLD", "0.35"))
LOG_EVERY_FRAMES = max(1, int(os.environ.get("LOG_EVERY_FRAMES", "25")))

cv2.setNumThreads(4)

print("=== Initialising face-swap worker ===", flush=True)

try:
    ort.preload_dlls()
except Exception as exc:
    print(f"ONNX DLL preload warning: {exc}", flush=True)

available = ort.get_available_providers()
print(f"Available ONNX providers: {available}", flush=True)

if "CUDAExecutionProvider" not in available:
    raise RuntimeError("CUDAExecutionProvider is unavailable.")

PROVIDERS = [
    (
        "CUDAExecutionProvider",
        {"cudnn_conv_algo_search": "HEURISTIC"},
    )
]

face_app = insightface.app.FaceAnalysis(
    name="buffalo_l",
    root="/root/.insightface",
    allowed_modules=["detection", "recognition"],
    providers=PROVIDERS,
)
face_app.prepare(
    ctx_id=0,
    det_thresh=DETECTION_THRESHOLD,
    det_size=(640, 640),
)

swapper = insightface.model_zoo.get_model(
    os.path.join(MODEL_DIR, "inswapper_128.onnx"),
    download=False,
    providers=PROVIDERS,
)

occ_session = ort.InferenceSession(
    os.path.join(MODEL_DIR, "face_occluder.onnx"),
    providers=PROVIDERS,
)

enh_session = None
enh_input_name = None
enh_size = None
enh_template = None

occ_input = occ_session.get_inputs()[0]
occ_shape = occ_input.shape
occ_nchw = len(occ_shape) == 4 and occ_shape[1] == 3

try:
    if occ_nchw:
        occ_size = (int(occ_shape[3]), int(occ_shape[2]))
    else:
        occ_size = (int(occ_shape[2]), int(occ_shape[1]))
except (TypeError, ValueError):
    occ_size = (256, 256)

mask_cache = {}


def check_cuda(label, session):
    active = session.get_providers()
    print(f"{label} providers: {active}", flush=True)
    if "CUDAExecutionProvider" not in active:
        raise RuntimeError(f"{label} does not have CUDA enabled.")


for model_name, model in face_app.models.items():
    check_cuda(model_name, model.session)

check_cuda("Swapper", swapper.session)
check_cuda("Occluder", occ_session)

print("=== Worker ready ===", flush=True)


# ------------------------------------------------------------
# Utilities
# ------------------------------------------------------------

def normalise(vector):
    vector = np.asarray(vector, dtype=np.float32)
    if vector.ndim != 1 or not np.all(np.isfinite(vector)):
        raise ValueError("Invalid face embedding.")
    length = float(np.linalg.norm(vector))
    if length < 1e-8:
        raise ValueError("Face embedding has zero length.")
    return vector / length


def resolve_input_to_file(data_or_url, out_path):
    if not isinstance(data_or_url, str) or not data_or_url:
        raise ValueError("Media must be a URL or base64 string.")

    if data_or_url.startswith(("https://", "http://")):
        with requests.get(
            data_or_url,
            stream=True,
            timeout=(20, 180),
        ) as response:
            response.raise_for_status()
            with open(out_path, "wb") as handle:
                for chunk in response.iter_content(1024 * 1024):
                    if chunk:
                        handle.write(chunk)
    else:
        encoded = data_or_url
        if encoded.startswith("data:"):
            encoded = encoded.split(",", 1)[1]
        with open(out_path, "wb") as handle:
            handle.write(base64.b64decode(encoded))


def decode_image(data_or_url, directory, index):
    path = os.path.join(directory, f"source_{index}.img")
    resolve_input_to_file(data_or_url, path)
    image = cv2.imread(path)
    if image is None:
        raise ValueError(f"Cannot decode replacement image {index + 1}.")
    return image


@contextmanager
def timed(stats, stage):
    started = time.perf_counter()
    try:
        yield
    finally:
        stats[stage] = stats.get(stage, 0.0) + (
            time.perf_counter() - started
        )


def box_mask(size, blur=0.4):
    key = (size, blur)
    if key not in mask_cache:
        amount = int(size * 0.4 * blur)
        edge = max(amount // 2, 1)
        mask = np.ones((size, size), dtype=np.float32)
        mask[:edge, :] = 0
        mask[-edge:, :] = 0
        mask[:, :edge] = 0
        mask[:, -edge:] = 0
        mask_cache[key] = cv2.GaussianBlur(
            mask, (0, 0), max(amount * 0.2, 0.1)
        )
    return mask_cache[key]


def occlusion_mask(crop_bgr):
    image = cv2.resize(crop_bgr, occ_size).astype(np.float32) / 255.0

    if occ_nchw:
        image = image.transpose(2, 0, 1)

    tensor = np.ascontiguousarray(image[None])
    output = occ_session.run(None, {occ_input.name: tensor})[0][0]
    mask = np.clip(np.squeeze(output), 0, 1).astype(np.float32)

    if mask.ndim != 2:
        raise RuntimeError(
            f"Unexpected occluder output shape: {output.shape}"
        )

    mask = cv2.resize(mask, (crop_bgr.shape[1], crop_bgr.shape[0]))
    mask = cv2.GaussianBlur(mask, (0, 0), 3)
    mask = (np.clip(mask, 0.4, 1.0) - 0.4) * 1.6
    return np.clip(mask, 0, 1)


def paste_crop(frame, crop, mask, matrix):
    inverse = cv2.invertAffineTransform(matrix)

    height, width = crop.shape[:2]
    corners = np.array(
        [[[0, 0], [width, 0], [width, height], [0, height]]],
        dtype=np.float32,
    )
    points = cv2.transform(corners, inverse)[0]

    frame_h, frame_w = frame.shape[:2]
    x1 = max(0, int(np.floor(points[:, 0].min())) - 2)
    y1 = max(0, int(np.floor(points[:, 1].min())) - 2)
    x2 = min(frame_w, int(np.ceil(points[:, 0].max())) + 2)
    y2 = min(frame_h, int(np.ceil(points[:, 1].max())) + 2)

    if x2 <= x1 or y2 <= y1:
        return frame

    local_inverse = inverse.copy()
    local_inverse[0, 2] -= x1
    local_inverse[1, 2] -= y1
    size = (x2 - x1, y2 - y1)

    warped_crop = cv2.warpAffine(
        crop,
        local_inverse,
        size,
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    ).astype(np.float32)

    warped_mask = cv2.warpAffine(
        mask,
        local_inverse,
        size,
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    alpha = np.clip(warped_mask, 0, 1)[:, :, None]
    original = frame[y1:y2, x1:x2].astype(np.float32)

    frame[y1:y2, x1:x2] = np.clip(
        original * (1.0 - alpha) + warped_crop * alpha,
        0,
        255,
    ).astype(np.uint8)

    return frame


# ------------------------------------------------------------
# Swap and optional enhancement
# ------------------------------------------------------------

def swap_face(frame, face, source_face, stats):
    with timed(stats, "swap"):
        fake, matrix = swapper.get(
            frame, face, source_face, paste_back=False
        )

    if fake is None:
        raise RuntimeError("Swapper returned an empty face crop.")

    fake = np.ascontiguousarray(fake)
    size = fake.shape[0]

    with timed(stats, "occlusion"):
        original_crop = cv2.warpAffine(
            frame, matrix, (size, size), borderValue=0
        )
        mask = np.minimum(
            box_mask(size), occlusion_mask(original_crop)
        )

    with timed(stats, "composite"):
        return paste_crop(frame, fake, mask, matrix)


def load_enhancer():
    global enh_session, enh_input_name, enh_size, enh_template

    if enh_session is not None:
        return

    print("Loading GPEN enhancer...", flush=True)
    enh_session = ort.InferenceSession(
        os.path.join(MODEL_DIR, "enhancer.onnx"),
        providers=PROVIDERS,
    )
    check_cuda("Enhancer", enh_session)

    model_input = enh_session.get_inputs()[0]
    enh_input_name = model_input.name
    enh_size = int(model_input.shape[2])

    enh_template = np.array(
        [
            [0.37691676, 0.46864664],
            [0.62285697, 0.46912813],
            [0.50123859, 0.61331904],
            [0.39308822, 0.72541100],
            [0.61150205, 0.72490465],
        ],
        dtype=np.float32,
    ) * enh_size


def enhance_face(swapped, face):
    blend = float(np.clip(ENHANCE_BLEND, 0, 1))
    if blend == 0:
        return swapped

    matrix, _ = cv2.estimateAffinePartial2D(
        face.kps.astype(np.float32),
        enh_template,
        method=cv2.LMEDS,
    )
    if matrix is None:
        return swapped

    crop = cv2.warpAffine(
        swapped,
        matrix,
        (enh_size, enh_size),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )

    tensor = crop[:, :, ::-1].astype(np.float32) / 127.5 - 1.0
    tensor = np.ascontiguousarray(tensor.transpose(2, 0, 1)[None])

    result = enh_session.run(
        None, {enh_input_name: tensor}
    )[0][0]

    result = (np.clip(result, -1, 1) + 1.0) * 127.5
    result = np.rint(result.transpose(1, 2, 0))
    result = np.ascontiguousarray(result[:, :, ::-1])

    mixed = (
        crop.astype(np.float32) * (1.0 - blend)
        + result.astype(np.float32) * blend
    )
    return paste_crop(swapped, mixed, box_mask(enh_size, 0.25), matrix)


def apply_swaps(frame, targets, enhance, stats):
    with timed(stats, "detect_recognise"):
        faces = face_app.get(frame)

    swapped_count = 0

    for face in faces:
        embedding = face.normed_embedding
        similarities = [
            float(np.dot(embedding, target["target_embedding"]))
            for target in targets
        ]
        best_index = int(np.argmax(similarities))

        if similarities[best_index] < MATCH_THRESHOLD:
            continue

        frame = swap_face(
            frame, face, targets[best_index]["source_face"], stats
        )

        if enhance:
            with timed(stats, "enhance"):
                frame = enhance_face(frame, face)

        swapped_count += 1

    return frame, swapped_count


# ------------------------------------------------------------
# Face scanning
# ------------------------------------------------------------

def collect_faces(frame, detections, min_size=0):
    if frame is None:
        return

    for face in face_app.get(frame):
        x1, y1, x2, y2 = face.bbox.astype(int)
        x1, y1 = max(0, x1), max(0, y1)
        x2 = min(frame.shape[1], x2)
        y2 = min(frame.shape[0], y2)

        if x2 - x1 <= min_size or y2 - y1 <= min_size:
            continue

        detections.append(
            {
                "crop": frame[y1:y2, x1:x2].copy(),
                "embedding": face.normed_embedding,
                "score": (x2 - x1) * (y2 - y1),
            }
        )


def cluster_embeddings(detections):
    clusters = []

    for index, detection in enumerate(detections):
        for cluster in clusters:
            centroid = normalise(np.mean(
                [detections[i]["embedding"] for i in cluster],
                axis=0,
            ))
            if float(np.dot(detection["embedding"], centroid)) >= 0.58:
                cluster.append(index)
                break
        else:
            clusters.append([index])

    characters = []

    for character_id, cluster in enumerate(clusters):
        best = max(cluster, key=lambda i: detections[i]["score"])
        centroid = normalise(np.mean(
            [detections[i]["embedding"] for i in cluster],
            axis=0,
        ))
        ok, buffer = cv2.imencode(".jpg", detections[best]["crop"])
        if not ok:
            continue

        characters.append(
            {
                "character_id": character_id,
                "thumbnail_base64": base64.b64encode(
                    buffer.tobytes()
                ).decode("ascii"),
                "embedding": centroid.tolist(),
            }
        )

    return characters


def detect_unique_people(path, animated):
    detections = []

    if not animated:
        image = cv2.imread(path)
        if image is None:
            raise ValueError("Cannot decode target image.")
        collect_faces(image, detections)
    else:
        cap = cv2.VideoCapture(path)
        try:
            if not cap.isOpened():
                raise ValueError("Cannot open target video/GIF.")

            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 100
            step = max(1, total // 30)
            index = 0

            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                if index % step == 0:
                    collect_faces(frame, detections, min_size=40)
                index += 1
        finally:
            cap.release()

    return cluster_embeddings(detections)


# ------------------------------------------------------------
# Output encoding
# ------------------------------------------------------------

def ffmpeg_error(log_file):
    log_file.flush()
    log_file.seek(0)
    return log_file.read().decode("utf-8", errors="replace")[-6000:]


def shrink_mp4_to_limit(output_path, duration_sec):
    size_bytes = os.path.getsize(output_path)
    if size_bytes <= MAX_OUTPUT_BYTES:
        return

    audio_kbps = 64
    target_mb = MAX_OUTPUT_MB * 0.92
    video_kbps = max(200, int((target_mb * 8192) / max(duration_sec, 1.0)) - audio_kbps)
    shrunk_path = output_path + ".shrunk.mp4"

    print(
        f"SHRINKING OUTPUT: {size_bytes} bytes > {MAX_OUTPUT_BYTES} bytes, "
        f"re-encoding at {video_kbps}k...",
        flush=True,
    )

    res = subprocess.run(
        [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-i", output_path,
            "-c:v", "libx264",
            "-preset", "veryfast",
            "-b:v", f"{video_kbps}k",
            "-maxrate", f"{video_kbps}k",
            "-bufsize", f"{video_kbps * 2}k",
            "-pix_fmt", "yuv420p",
            "-c:a", "aac",
            "-b:a", f"{audio_kbps}k",
            "-movflags", "+faststart",
            shrunk_path,
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        timeout=180,
    )
    if res.returncode != 0:
        raise RuntimeError(
            "Size-cap re-encode failed:\n"
            + res.stderr.decode("utf-8", errors="replace")[-4000:]
        )
    os.replace(shrunk_path, output_path)


def encode_video(path, output_path, targets, enhance, stats):
    cap = cv2.VideoCapture(path)
    proc = None
    count = 0
    swapped_count = 0
    started = time.perf_counter()

    try:
        if not cap.isOpened():
            raise ValueError("Cannot open input video.")

        fps = float(cap.get(cv2.CAP_PROP_FPS))
        if not np.isfinite(fps) or fps <= 0 or fps > 120:
            fps = 25.0

        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        ok, first_frame = cap.read()
        if not ok:
            raise ValueError("Cannot read the first video frame.")

        height, width = first_frame.shape[:2]
        width -= width % 2
        height -= height % 2

        if width < 2 or height < 2:
            raise ValueError("Invalid video dimensions.")

        est_duration = max((total if total > 0 else 1500) / fps, 1.0)
        audio_kbps = 96
        video_kbps = max(250, int((MAX_OUTPUT_MB * 8192) / est_duration) - audio_kbps)

        print(
            f"VIDEO START: {width}x{height}, fps={fps:.3f}, "
            f"frames={total}, encoder=libx264, preset={X264_PRESET}, "
            f"crf={OUTPUT_CRF}, max_kbps={video_kbps}, enhance={enhance}",
            flush=True,
        )

        command = [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-f", "rawvideo",
            "-pix_fmt", "bgr24",
            "-s", f"{width}x{height}",
            "-r", str(fps),
            "-i", "-",
            "-i", path,
            "-map", "0:v:0",
            "-map", "1:a:0?",
            "-c:v", "libx264",
            "-preset", X264_PRESET,
            "-crf", OUTPUT_CRF,
            "-maxrate", f"{video_kbps}k",
            "-bufsize", f"{video_kbps * 2}k",
            "-pix_fmt", "yuv420p",
            "-c:a", "aac",
            "-b:a", f"{audio_kbps}k",
            "-shortest",
            "-movflags", "+faststart",
            output_path,
        ]

        read_q = queue.Queue(maxsize=16)
        write_q = queue.Queue(maxsize=16)
        stop_event = threading.Event()
        thread_errors = []

        def reader():
            try:
                read_q.put(first_frame)
                while not stop_event.is_set():
                    ok_r, f = cap.read()
                    if not ok_r:
                        break
                    read_q.put(f)
            except Exception as exc:
                thread_errors.append(exc)
            finally:
                read_q.put(None)

        with tempfile.TemporaryFile() as error_log:
            proc = subprocess.Popen(
                command,
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=error_log,
            )

            def writer():
                try:
                    while True:
                        buf = write_q.get()
                        if buf is None:
                            break
                        proc.stdin.write(buf)
                except Exception as exc:
                    thread_errors.append(exc)
                    stop_event.set()
                finally:
                    if proc.stdin and not proc.stdin.closed:
                        try:
                            proc.stdin.close()
                        except (BrokenPipeError, OSError):
                            pass

            t_read = threading.Thread(target=reader, daemon=True)
            t_write = threading.Thread(target=writer, daemon=True)
            t_read.start()
            t_write.start()

            try:
                while True:
                    with timed(stats, "decode"):
                        frame = read_q.get()
                    if frame is None:
                        break

                    result, changed = apply_swaps(
                        frame, targets, enhance, stats
                    )
                    swapped_count += changed

                    result = np.ascontiguousarray(result[:height, :width])
                    with timed(stats, "encode_write"):
                        write_q.put(result.tobytes())

                    count += 1

                    if count % LOG_EVERY_FRAMES == 0:
                        elapsed = time.perf_counter() - started
                        rate = count / max(elapsed, 1e-6)
                        eta = (
                            f"{(total - count) / rate:.1f}s"
                            if total > count else "unknown"
                        )
                        print(
                            f"PROGRESS: frame={count}/{total} "
                            f"processing_fps={rate:.2f} "
                            f"elapsed={elapsed:.1f}s eta={eta} "
                            f"swapped_faces={swapped_count}",
                            flush=True,
                        )

                    if thread_errors:
                        raise thread_errors[0]

            except Exception:
                stop_event.set()
                if proc.poll() is None:
                    proc.terminate()
                raise
            finally:
                write_q.put(None)
                t_read.join(timeout=15)
                t_write.join(timeout=30)

            if thread_errors:
                raise RuntimeError(
                    f"FFmpeg I/O error: {thread_errors[0]}\n"
                    + ffmpeg_error(error_log)
                )

            try:
                return_code = proc.wait(timeout=180)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
                raise RuntimeError(
                    "FFmpeg did not finish within 180 seconds.\n"
                    + ffmpeg_error(error_log)
                )

            if return_code != 0:
                raise RuntimeError(
                    f"FFmpeg exited with code {return_code}:\n"
                    + ffmpeg_error(error_log)
                )

    finally:
        cap.release()

    if not os.path.isfile(output_path) or os.path.getsize(output_path) == 0:
        raise RuntimeError("FFmpeg produced an empty output file.")

    actual_duration = max(count / fps, 1.0)
    shrink_mp4_to_limit(output_path, actual_duration)

    print(
        f"VIDEO DONE: frames={count}, "
        f"swapped_faces={swapped_count}, "
        f"bytes={os.path.getsize(output_path)}, "
        f"elapsed={time.perf_counter() - started:.2f}s",
        flush=True,
    )
    return count, swapped_count


def execute_swap(path, media_type, targets, pipeline, directory):
    if pipeline not in {"fast", "enhanced", "gfpgan", "codeformer"}:
        raise ValueError(f"Unknown pipeline: {pipeline}")

    enhance = pipeline != "fast"
    if enhance:
        load_enhancer()

    stats = {}
    started = time.perf_counter()

    if media_type == "image":
        frame = cv2.imread(path)
        if frame is None:
            raise ValueError("Cannot decode target image.")

        result, changed = apply_swaps(frame, targets, enhance, stats)
        ok, buffer = cv2.imencode(
            ".jpg", result, [cv2.IMWRITE_JPEG_QUALITY, 95]
        )
        if not ok:
            raise RuntimeError("JPEG encoding failed.")

        encoded = base64.b64encode(buffer.tobytes()).decode("ascii")
        frames = 1

    else:
        output_path = os.path.join(directory, "output.mp4")
        frames, changed = encode_video(
            path, output_path, targets, enhance, stats
        )

        if media_type == "gif":
            gif_path = os.path.join(directory, "output.gif")
            conversion = subprocess.run(
                [
                    "ffmpeg", "-y", "-hide_banner",
                    "-loglevel", "error",
                    "-i", output_path,
                    "-filter_complex",
                    "split[a][b];"
                    "[a]palettegen=stats_mode=diff[p];"
                    "[b][p]paletteuse=dither=bayer:bayer_scale=5",
                    "-loop", "0",
                    gif_path,
                ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                timeout=180,
            )
            if conversion.returncode != 0:
                raise RuntimeError(
                    "GIF conversion failed:\n"
                    + conversion.stderr.decode(
                        "utf-8", errors="replace"
                    )[-6000:]
                )
            output_path = gif_path

        with timed(stats, "base64"):
            with open(output_path, "rb") as handle:
                encoded = base64.b64encode(handle.read()).decode("ascii")

    total_seconds = time.perf_counter() - started
    timings = {key: round(value, 3) for key, value in stats.items()}
    print(f"STAGE TIMINGS: {timings}", flush=True)

    return {
        "status": "success",
        "media_type": media_type,
        "base64": encoded,
        "metrics": {
            "frames": frames,
            "swapped_face_instances": changed,
            "processing_seconds": round(total_seconds, 3),
            "stage_seconds": timings,
        },
    }


# ------------------------------------------------------------
# RunPod entry point
# ------------------------------------------------------------

def handler(event):
    job_id = event.get("id", "unknown")
    job = event.get("input", {})

    print(
        f"JOB START: id={job_id}, "
        f"action={job.get('action', 'swap')}",
        flush=True,
    )

    try:
        media = job.get("media")
        if not media:
            raise ValueError("Missing 'media' payload.")

        if job.get("is_gif"):
            media_type, extension = "gif", "gif"
        elif job.get("is_video", True):
            media_type, extension = "video", "mp4"
        else:
            media_type, extension = "image", "jpg"

        action = job.get("action", "swap")

        with tempfile.TemporaryDirectory(prefix="face_swap_") as directory:
            path = os.path.join(directory, f"input.{extension}")

            started = time.perf_counter()
            resolve_input_to_file(media, path)
            print(
                f"INPUT READY: bytes={os.path.getsize(path)}, "
                f"seconds={time.perf_counter() - started:.2f}",
                flush=True,
            )

            if action == "detect":
                characters = detect_unique_people(
                    path, animated=media_type != "image"
                )
                return {
                    "status": "success",
                    "characters": characters,
                }

            if action != "swap":
                raise ValueError(f"Unknown action: {action}")

            swaps = job.get("swaps", [])
            if not swaps:
                raise ValueError("No replacement faces were selected.")

            targets = []

            for index, specification in enumerate(swaps):
                source_image = decode_image(
                    specification["new_face"], directory, index
                )
                source_faces = face_app.get(source_image)

                if not source_faces:
                    raise ValueError(
                        f"No face detected in replacement image {index + 1}."
                    )

                if len(source_faces) > 1:
                    raise ValueError(
                        f"Replacement image {index + 1} contains multiple "
                        "faces. Upload an image with only one person."
                    )

                embedding = normalise(
                    specification["target_embedding"]
                )
                expected_shape = source_faces[0].normed_embedding.shape
                if embedding.shape != expected_shape:
                    raise ValueError("Target embedding has invalid dimensions.")

                targets.append(
                    {
                        "target_embedding": embedding,
                        "source_face": source_faces[0],
                    }
                )

            return execute_swap(
                path,
                media_type,
                targets,
                job.get("pipeline", "fast"),
                directory,
            )

    except Exception as exc:
        traceback.print_exc()
        return {
            "status": "failed",
            "error": str(exc),
        }

    finally:
        print(f"JOB END: id={job_id}", flush=True)


if __name__ == "__main__":
    runpod.serverless.start({"handler": handler})
