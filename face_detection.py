# -*- coding: utf-8 -*-
"""
Лабораторна робота №5 — комп'ютерний зір з OpenCV.
Детекція облич каскадом Хаара на зображенні або у відеопотоці з вебкамери.

Використання:
    python face_detection.py
    python face_detection.py --image images/test.jpg --output results/result.jpg
    python face_detection.py --camera
"""

import argparse
import ctypes
import os
import shutil
import sys
import tempfile

import cv2
import numpy as np

# Коректний вивід українських символів у консолі Windows
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# XML-файл каскаду Хаара для фронтальних облич.
# У OpenCV 4.x він є у cv2.data.haarcascades. У OpenCV 5.x клас CascadeClassifier
# та XML-каскади вилучено з пакета, тому передбачено сумісний режим на YuNet.
CASCADE_FILENAME = "haarcascade_frontalface_default.xml"
CASCADE_BUNDLED = os.path.join(cv2.data.haarcascades, CASCADE_FILENAME)
CASCADE_LOCAL = os.path.join(BASE_DIR, "models", CASCADE_FILENAME)

# Нейромережева модель YuNet — резервний детектор для OpenCV 5.x
YUNET_FILENAME = "face_detection_yunet_2023mar.onnx"
YUNET_LOCAL = os.path.join(BASE_DIR, "models", YUNET_FILENAME)

GREEN = (0, 255, 0)


def parse_args() -> argparse.Namespace:
    """Розбирає аргументи командного рядка."""
    parser = argparse.ArgumentParser(
        description="Детекція облич каскадом Хаара (OpenCV).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--image",
        default=os.path.join("images", "test.jpg"),
        help="шлях до вхідного зображення",
    )
    parser.add_argument(
        "--output",
        default=os.path.join("results", "result.jpg"),
        help="шлях для збереження результату",
    )
    parser.add_argument(
        "--scale-factor",
        type=float,
        default=1.1,
        help="крок масштабу піраміди зображень (>1.0, режим каскаду Хаара)",
    )
    parser.add_argument(
        "--min-neighbors",
        type=int,
        default=5,
        help="мінімальна кількість сусідніх детекцій (режим каскаду Хаара)",
    )
    parser.add_argument(
        "--min-size",
        type=int,
        default=30,
        help="мінімальний розмір обличчя у пікселях",
    )
    parser.add_argument(
        "--camera",
        action="store_true",
        help="режим вебкамери (вихід — клавіша ESC)",
    )
    parser.add_argument(
        "--save-gray",
        action="store_true",
        help="зберегти grayscale-версію зображення (results/gray.jpg)",
    )
    parser.add_argument(
        "--log",
        default=os.path.join("results", "detection_log.txt"),
        help="файл журналу з кількістю та координатами облич",
    )
    return parser.parse_args()


def resolve_path(path: str) -> str:
    """Робить відносний шлях абсолютним відносно каталогу скрипта."""
    if os.path.isabs(path):
        return path
    return os.path.join(BASE_DIR, path)


def load_image(path: str):
    """Читає зображення з підтримкою кириличних шляхів (cv2.imread на Windows не працює)."""
    if not os.path.exists(path):
        return None
    data = np.fromfile(path, dtype=np.uint8)
    if data.size == 0:
        return None
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def save_image(path: str, image) -> None:
    """Зберігає зображення з підтримкою кириличних шляхів."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    extension = os.path.splitext(path)[1] or ".jpg"
    ok, buffer = cv2.imencode(extension, image)
    if not ok:
        raise RuntimeError(f"Не вдалося закодувати зображення: {path}")
    buffer.tofile(path)


def get_short_path(path: str) -> str:
    """Повертає ASCII-сумісний короткий шлях Windows (потрібен для ONNX-моделі)."""
    if os.name != "nt":
        return path
    buffer = ctypes.create_unicode_buffer(1024)
    length = ctypes.windll.kernel32.GetShortPathNameW(path, buffer, 1024)
    if 0 < length < 1024:
        return buffer.value
    return path


def ascii_model_path(path: str) -> str:
    """Копіює модель у тимчасовий ASCII-каталог, якщо шлях містить кирилицю."""
    if path.isascii():
        return path

    temp_dir = get_short_path(tempfile.gettempdir())
    target = os.path.join(temp_dir, "yunet_face.onnx")
    if not os.path.exists(target) or os.path.getsize(target) != os.path.getsize(path):
        shutil.copyfile(path, target)
    return target


class HaarDetector:
    """Класичний детектор облич на каскаді Хаара (OpenCV 4.x)."""

    name = "CascadeClassifier (каскад Хаара)"

    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.cascade = self._load_cascade()

    @staticmethod
    def _load_cascade() -> "cv2.CascadeClassifier":
        if os.path.exists(CASCADE_BUNDLED):
            cascade_path = CASCADE_BUNDLED
        else:
            cascade_path = CASCADE_LOCAL

        if not os.path.exists(cascade_path):
            raise FileNotFoundError(
                f"Не знайдено каскад Хаара: {cascade_path}. "
                "Запустіть: python prepare_sample.py"
            )

        cascade = cv2.CascadeClassifier(cascade_path)
        if cascade.empty():
            raise RuntimeError(f"Не вдалося завантажити каскад: {cascade_path}")
        return cascade

    def detect(self, gray):
        """Запускає detectMultiScale і повертає список прямокутників (x, y, w, h)."""
        faces = self.cascade.detectMultiScale(
            gray,
            scaleFactor=self.args.scale_factor,
            minNeighbors=self.args.min_neighbors,
            minSize=(self.args.min_size, self.args.min_size),
            flags=cv2.CASCADE_SCALE_IMAGE,
        )
        return [tuple(int(value) for value in face) for face in faces]


class YuNetDetector:
    """Сумісний детектор для OpenCV 5.x, де CascadeClassifier вже відсутній.

    Використовує легку нейромережу YuNet через cv2.FaceDetectorYN.
    Вхідним даним залишається grayscale-зображення (конвертується назад у BGR).
    """

    name = "FaceDetectorYN (YuNet) — сумісний режим для OpenCV 5.x"

    def __init__(self, args: argparse.Namespace):
        if not os.path.exists(YUNET_LOCAL):
            raise FileNotFoundError(
                f"Не знайдено модель YuNet: {YUNET_LOCAL}. "
                "Запустіть: python prepare_sample.py"
            )
        model_path = ascii_model_path(YUNET_LOCAL)
        # scoreThreshold=0.6, nmsThreshold=0.3, topK=5000
        self.detector = cv2.FaceDetectorYN.create(
            model_path, "", (320, 320), 0.6, 0.3, 5000
        )
        self.min_size = args.min_size

    def detect(self, gray):
        height, width = gray.shape[:2]
        self.detector.setInputSize((width, height))
        bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        _, raw_faces = self.detector.detect(bgr)

        faces = []
        if raw_faces is not None:
            for row in raw_faces:
                x, y, w, h = (int(round(float(value))) for value in row[:4])
                if w >= self.min_size and h >= self.min_size:
                    faces.append((x, y, w, h))
        return faces


def create_detector(args: argparse.Namespace):
    """Створює доступний детектор: каскад Хаара або YuNet (для OpenCV 5.x)."""
    if hasattr(cv2, "CascadeClassifier"):
        return HaarDetector(args)

    print(
        "[увага] У цій версії OpenCV клас CascadeClassifier відсутній "
        f"(OpenCV {cv2.__version__}). Використовуємо сумісний детектор YuNet."
    )
    return YuNetDetector(args)


def annotate(image, faces):
    """Малює зелені рамки та нумерує знайдені обличчя."""
    # Товщина ліній і розмір шрифту залежать від розміру зображення,
    # щоб рамки були добре видно і на маленьких, і на великих фото
    min_side = min(image.shape[:2])
    line_width = max(2, int(round(min_side / 700)))
    font_scale = max(0.5, min(1.5, min_side / 1200 * 0.5))

    for index, (x, y, w, h) in enumerate(faces, start=1):
        cv2.rectangle(image, (x, y), (x + w, y + h), GREEN, line_width)
        # Підпис із номером обличчя над рамкою
        cv2.putText(
            image,
            str(index),
            (x, max(y - 6, int(18 * font_scale))),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            GREEN,
            line_width,
            cv2.LINE_AA,
        )
    return image


def write_log(path: str, image_path: str, detector_name: str, args, faces, image_size) -> None:
    """Записує у текстовий журнал параметри, кількість і координати облич."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    width, height = image_size
    lines = [
        "Лабораторна робота №5 — детекція облич (OpenCV)",
        f"Зображення: {image_path}",
        f"Розмір: {width}x{height}",
        f"Детектор: {detector_name}",
        f"scaleFactor={args.scale_factor}, "
        f"minNeighbors={args.min_neighbors}, minSize={args.min_size}",
        f"Знайдено облич: {len(faces)}",
        "",
        "Координати (x, y, ширина, висота):",
    ]
    if len(faces) == 0:
        lines.append("  облич не знайдено")
    else:
        for index, (x, y, w, h) in enumerate(faces, start=1):
            lines.append(f"  {index}: x={x}, y={y}, w={w}, h={h}")

    with open(path, "w", encoding="utf-8") as log_file:
        log_file.write("\n".join(lines) + "\n")


def process_image(args) -> int:
    """Обробляє одне зображення: grayscale -> детектор -> рамки -> збереження."""
    image_path = resolve_path(args.image)
    output_path = resolve_path(args.output)

    image = load_image(image_path)
    if image is None:
        print(f"[помилка] Не вдалося відкрити зображення: {image_path}")
        print("Спочатку запустіть: python prepare_sample.py")
        return 1

    detector = create_detector(args)

    # Крок 1. Перетворення у відтінки сірого
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    # Вирівнювання гістограми покращує контраст і стабільність детекції
    gray_equalized = cv2.equalizeHist(gray)

    # Крок 2. Детекція облич
    faces = detector.detect(gray_equalized)

    # Крок 3. Малювання прямокутників на кольоровому зображенні
    result = annotate(image.copy(), faces)

    # Крок 4. Збереження результату
    save_image(output_path, result)

    if args.save_gray:
        gray_path = os.path.join(os.path.dirname(output_path), "gray.jpg")
        save_image(gray_path, gray_equalized)
        print(f"Grayscale збережено: {gray_path}")

    # Крок 5. Вивід та журнал
    height, width = gray.shape[:2]
    print(f"Детектор: {detector.name}")
    print(f"Зображення: {image_path} ({width}x{height})")
    print(f"Знайдено облич: {len(faces)}")
    for index, (x, y, w, h) in enumerate(faces, start=1):
        print(f"  {index}: x={x}, y={y}, w={w}, h={h}")
    print(f"Результат збережено: {output_path}")

    log_path = resolve_path(args.log)
    write_log(log_path, image_path, detector.name, args, faces, (width, height))
    print(f"Журнал збережено: {log_path}")

    return 0


def process_camera(args) -> int:
    """Режим вебкамери: покадрова детекція, вихід клавішею ESC."""
    detector = create_detector(args)
    capture = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    if not capture.isOpened():
        # Деякі системи не підтримують CAP_DSHOW — пробуємо типовий бекенд
        capture = cv2.VideoCapture(0)
    if not capture.isOpened():
        print("[помилка] Не вдалося відкрити вебкамеру.")
        return 1

    print("Режим вебкамери запущено. Натисніть ESC для виходу.")
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                print("[помилка] Не вдалося отримати кадр із камери.")
                break

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            gray = cv2.equalizeHist(gray)
            faces = detector.detect(gray)
            annotate(frame, faces)

            cv2.putText(
                frame,
                f"Faces: {len(faces)}",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                GREEN,
                2,
                cv2.LINE_AA,
            )
            cv2.imshow("OpenCV face detection (ESC to exit)", frame)

            if cv2.waitKey(1) & 0xFF == 27:  # 27 — код клавіші ESC
                break
    finally:
        capture.release()
        cv2.destroyAllWindows()

    return 0


def main() -> int:
    args = parse_args()
    if args.camera:
        return process_camera(args)
    return process_image(args)


if __name__ == "__main__":
    raise SystemExit(main())
