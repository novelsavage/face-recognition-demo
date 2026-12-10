"""Face ID Studio: run face_demo.py with Python 3.

Keys:  R = register the biggest face   C = clear everyone   Q / Esc = quit
Add --people people.npz to keep registered faces between runs.
"""

from argparse import ArgumentParser
from pathlib import Path
import sys
from time import monotonic


HERE = Path(__file__).resolve().parent
DETECTOR = HERE / "models" / "face_detection_yunet_2023mar.onnx"
RECOGNIZER = HERE / "models" / "face_recognition_sface_2021dec.onnx"
MODEL_URL = "https://github.com/opencv/opencv_zoo/tree/main/models"

# SFace の論文・OpenCV公式サンプルが使うコサイン類似度のしきい値。
# これ以上なら「同じ人」とみなす。
THRESHOLD = 0.363
PANEL_W = 300
BG = (24, 19, 12)
INK = (178, 255, 160)
UNKNOWN = (90, 90, 255)


def load_models(cv):
    for path in (DETECTOR, RECOGNIZER):
        if not path.exists():
            raise SystemExit(f"Model not found: {path}\nDownload it from {MODEL_URL}")

    # 1段目: YuNet が「どこに顔があるか」を探す（YOLO の物体検出と同じ役割）。
    # 2段目: SFace が切り出した顔を 128 個の数値（特徴ベクトル）に変える。
    detector = cv.FaceDetectorYN.create(str(DETECTOR), "", (320, 320), 0.8, 0.3, 5000)
    recognizer = cv.FaceRecognizerSF.create(str(RECOGNIZER), "")
    return detector, recognizer


def detect(frame, detector):
    """Return faces as rows: x, y, w, h, 5 landmarks (x, y), score."""
    height, width = frame.shape[:2]
    detector.setInputSize((width, height))
    _, faces = detector.detect(frame)
    return [] if faces is None else list(faces)


def embed(frame, face, recognizer):
    # 目と口の位置を基準に顔を回転・拡大して 112x112 にそろえ（alignment）、
    # そのうえで特徴ベクトルを取り出す。そろえることで、首の傾きの影響が減る。
    aligned = recognizer.alignCrop(frame, face)
    return aligned, recognizer.feature(aligned).copy()


def best_match(feature, people, recognizer, cv):
    """Compare one face with every registered person. Returns [(name, score)] high to low."""
    scores = [(name, float(recognizer.match(feature, known, cv.FaceRecognizerSF_FR_COSINE)))
              for name, known in people.items()]
    return sorted(scores, key=lambda item: item[1], reverse=True)


def barcode(feature, width, cv, np):
    """Draw the 128 numbers as a color strip: the face, as the computer sees it."""
    values = feature.flatten()
    values = (values - values.min()) / (np.ptp(values) + 1e-9)
    row = (values * 255).astype(np.uint8)[None, :]
    strip = cv.applyColorMap(row, cv.COLORMAP_TURBO)
    return cv.resize(strip, (max(1, width), 14), interpolation=cv.INTER_NEAREST)


def draw_face(image, face, label, score, color, feature, cv, np):
    x, y, w, h = (int(v) for v in face[:4])
    cv.rectangle(image, (x, y), (x + w, y + h), color, 2)

    # 5点の目印（右目・左目・鼻・口の右端・口の左端）。
    for i in range(5):
        cv.circle(image, (int(face[4 + 2 * i]), int(face[5 + 2 * i])), 3, (0, 220, 255), -1)

    text = label if score is None else f"{label}  {score:.2f}"
    cv.rectangle(image, (x, y - 26), (x + max(w, 12 * len(text)), y), color, -1)
    cv.putText(image, text, (x + 4, y - 7), cv.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2, cv.LINE_AA)

    # 枠の下に特徴ベクトルのバーコードを貼る。画面からはみ出す部分は切る。
    strip = barcode(feature, w, cv, np)
    top, bottom = y + h + 4, y + h + 4 + strip.shape[0]
    left, right = max(0, x), min(image.shape[1], x + w)
    if 0 <= top and bottom <= image.shape[0] and left < right:
        image[top:bottom, left:right] = strip[:, left - x:right - x]


def draw_panel(height, aligned, scores, people_count, threshold, cv, np):
    """Right-hand panel: what the model sees, and how close each person is."""
    panel = np.full((height, PANEL_W, 3), BG, dtype=np.uint8)
    put = lambda text, y, color=INK, size=0.55: cv.putText(
        panel, text, (14, y), cv.FONT_HERSHEY_SIMPLEX, size, color, 1, cv.LINE_AA)

    put("FACE ID STUDIO", 30, size=0.7)
    put("R register  C clear  Q quit", 54, (150, 150, 150), 0.45)

    if aligned is None:
        put("no face", 100, (150, 150, 150))
        return panel

    # モデルに実際に入る 112x112 の顔を 2 倍で見せる。
    put("model input (aligned 112x112)", 92, (150, 150, 150), 0.45)
    crop = cv.resize(aligned, (224, 224), interpolation=cv.INTER_NEAREST)
    panel[102:326, 14:238] = crop

    put(f"cosine similarity ({people_count} registered)", 356, (150, 150, 150), 0.45)
    bar_x, bar_w = 14, PANEL_W - 28
    limit_x = bar_x + int(bar_w * threshold)
    y = 372
    for name, score in scores[:6]:
        if y + 40 > height:
            break
        color = INK if score >= threshold else UNKNOWN
        put(f"{name}  {score:+.2f}", y + 14, color, 0.5)
        cv.rectangle(panel, (bar_x, y + 20), (bar_x + bar_w, y + 32), (60, 60, 60), -1)
        cv.rectangle(panel, (bar_x, y + 20), (bar_x + int(bar_w * max(0.0, score)), y + 32), color, -1)

        # 縦線がしきい値。これを超えたら同じ人と判定する。
        cv.line(panel, (limit_x, y + 17), (limit_x, y + 35), (255, 255, 255), 1)
        y += 44
    if not scores:
        put("press R to register this face", 380, (150, 150, 150), 0.5)
    return panel


def annotate(frame, detector, recognizer, people, threshold, cv, np):
    """Detect, embed and label every face. Returns the picture and the biggest face's feature."""
    image = frame.copy()
    faces = detect(frame, detector)
    biggest = None
    for face in faces:
        aligned, feature = embed(frame, face, recognizer)
        scores = best_match(feature, people, recognizer, cv)
        if scores and scores[0][1] >= threshold:
            label, score, color = scores[0][0], scores[0][1], INK
        else:
            label, score, color = "Unknown", scores[0][1] if scores else None, UNKNOWN
        draw_face(image, face, label, score, color, feature, cv, np)
        area = face[2] * face[3]
        if biggest is None or area > biggest[0]:
            biggest = (area, aligned, feature, scores)

    aligned, feature, scores = (None, None, []) if biggest is None else biggest[1:]
    panel = draw_panel(image.shape[0], aligned, scores, len(people), threshold, cv, np)
    return np.hstack((image, panel)), feature


def enroll_from_file(spec, detector, recognizer, people, cv):
    # --enroll NAME=photo.jpg で、写真1枚から人を登録する。
    name, _, path = spec.partition("=")
    if not name or not path:
        raise SystemExit(f"--enroll needs NAME=PATH, got {spec!r}")
    photo = cv.imread(path)
    if photo is None:
        raise SystemExit(f"Could not read {path}")
    faces = detect(photo, detector)
    if not faces:
        raise SystemExit(f"No face found in {path}")
    face = max(faces, key=lambda f: f[2] * f[3])
    people[name] = embed(photo, face, recognizer)[1]
    print(f"registered {name} from {path}")


def ask_name(people):
    # 名前はターミナルで入力する（OpenCV の画面は日本語を描けないので英字で）。
    default = f"Person {len(people) + 1}"
    try:
        name = input(f"Name for this face [{default}]: ").strip()
    except EOFError:
        name = ""
    return name or default


def load_people(path, np):
    # 保存してあるのは顔写真ではなく、名前と 128 個の数値（特徴ベクトル）だけ。
    path = Path(path)
    if not path.exists():
        return {}
    with np.load(path, allow_pickle=False) as data:
        names, features = data["names"], data["features"]
    people = {str(name): feature[None, :].astype(np.float32) for name, feature in zip(names, features)}
    print(f"loaded {len(people)} people from {path}: {', '.join(people) or '-'}")
    return people


def save_people(path, people, np):
    # 登録や削除のたびに書き出すので、途中で落ちても登録は残る。
    # 一時ファイルに書いてから置き換え、書き込み途中のファイルが残らないようにする。
    path = Path(path)
    names = np.array(list(people), dtype=str)
    features = (np.vstack(list(people.values())) if people
                else np.zeros((0, 128), dtype=np.float32))
    temp = path.with_name(path.name + ".tmp.npz")
    np.savez(temp, names=names, features=features.astype(np.float32))
    temp.replace(path)
    print(f"saved {len(people)} people to {path}")


def open_camera(device, cv, *, platform=sys.platform):
    # Windowsでは DirectShow で読めないカメラもあるので、Media Foundation も試す。
    backends = (cv.CAP_DSHOW, cv.CAP_MSMF) if platform == "win32" else (cv.CAP_ANY,)
    for backend in backends:
        capture = cv.VideoCapture()
        try:
            if capture.open(device, backend):
                ok, image = capture.read()
                if ok and image is not None and image.size:
                    return capture
        except cv.error:
            pass
        capture.release()
    raise SystemExit("Could not read the camera. Check permissions or close other camera apps.")


def run_image(args, detector, recognizer, people, cv, np):
    # 静止画モード: 1枚に印を付けて表示（または保存）する。
    frame = cv.imread(args.image)
    if frame is None:
        raise SystemExit(f"Could not read {args.image}")
    image, _ = annotate(frame, detector, recognizer, people, args.threshold, cv, np)
    if args.save:
        cv.imwrite(args.save, image)
        print(f"saved {args.save}")
    if not args.no_window:
        cv.imshow("FACE ID STUDIO", image)
        cv.waitKey(0)
        cv.destroyAllWindows()


def run_camera(args, detector, recognizer, people, cv, np):
    title = "FACE ID STUDIO  /  LIVE"
    capture = open_camera(args.device, cv)
    started = monotonic()
    image = None
    try:
        while True:
            ok, frame = capture.read()
            if not ok or frame is None or not frame.size:
                raise SystemExit("No camera frame. Close other camera apps.")

            # 鏡のように左右を反転してから処理する。
            frame = cv.flip(frame, 1)
            image, feature = annotate(frame, detector, recognizer, people, args.threshold, cv, np)
            elapsed = monotonic() - started
            if args.no_window:
                if args.seconds is None or elapsed >= args.seconds:
                    break
                continue

            cv.imshow(title, image)
            key = cv.waitKey(1) & 255
            if key in (27, ord("q"), ord("Q")):
                break
            if key in (ord("r"), ord("R")):
                if feature is None:
                    print("No face to register.")
                else:
                    name = ask_name(people)
                    people[name] = feature
                    print(f"registered {name} ({len(people)} people)")
                    if args.people:
                        save_people(args.people, people, np)
            if key in (ord("c"), ord("C")):
                people.clear()
                print("cleared everyone")
                if args.people:
                    save_people(args.people, people, np)
            if args.seconds is not None and elapsed >= args.seconds:
                break
            try:
                if cv.getWindowProperty(title, cv.WND_PROP_VISIBLE) == 0:
                    break
            except cv.error:
                break
    except KeyboardInterrupt:
        pass
    finally:
        # --people を付けなければ、登録した特徴ベクトルは終了と同時に消える。
        capture.release()
        cv.destroyAllWindows()
    if args.save and image is not None:
        cv.imwrite(args.save, image)
        print(f"saved {args.save}")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, default=0, help="camera index (default: 0)")
    parser.add_argument("--image", metavar="PATH", help="use a photo instead of the camera")
    parser.add_argument("--enroll", action="append", default=[], metavar="NAME=PATH",
                        help="register a person from one photo (repeatable)")
    parser.add_argument("--people", metavar="PATH",
                        help="load registered faces from this .npz file and save every change to it")
    parser.add_argument("--threshold", type=float, default=THRESHOLD,
                        help=f"cosine similarity needed to say 'same person' (default: {THRESHOLD})")
    parser.add_argument("--seconds", type=float, help="close automatically after this many seconds")
    parser.add_argument("--save", metavar="PATH", help="save the last annotated frame")
    parser.add_argument("--no-window", action="store_true", help="do not open a window (for testing)")
    args = parser.parse_args()

    try:
        import cv2 as cv
        import numpy as np
    except ImportError as exc:
        python = "python" if sys.platform == "win32" else "python3"
        raise SystemExit(f'Install OpenCV: {python} -m pip install "opencv-python<5"') from exc
    if not hasattr(cv, "FaceRecognizerSF"):
        raise SystemExit("This OpenCV is too old. Use opencv-python 4.7 or newer.")

    detector, recognizer = load_models(cv)
    if args.people and not args.people.endswith(".npz"):
        parser.error("--people must end with .npz")
    people = load_people(args.people, np) if args.people else {}
    for spec in args.enroll:
        enroll_from_file(spec, detector, recognizer, people, cv)
    if args.people and args.enroll:
        save_people(args.people, people, np)

    if args.image:
        run_image(args, detector, recognizer, people, cv, np)
    else:
        run_camera(args, detector, recognizer, people, cv, np)


if __name__ == "__main__":
    main()
