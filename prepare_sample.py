# -*- coding: utf-8 -*-
"""
Підготовка тестового зображення та моделі детектора для лабораторної роботи №5.

Скрипт завантажує публічне групове фото з Вікісховища
(Сольвеївський конгрес 1927 року), а якщо це не вдалося —
бере стандартний приклад OpenCV lena.jpg і робить колаж із двох копій,
щоб у кадрі гарантовано було два обличчя.

Також готує модель детектора:
  * OpenCV 4.x — XML-каскад Хаара (cv2.data.haarcascades);
  * OpenCV 5.x — модель YuNet, бо CascadeClassifier у 5.x вилучено.

Результат зображення зберігається у images/test.jpg.
"""

import os
import sys
import urllib.request

import cv2
import numpy as np

# Гарантуємо коректний вивід українських символів у консолі Windows
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
IMAGES_DIR = os.path.join(BASE_DIR, "images")
MODELS_DIR = os.path.join(BASE_DIR, "models")
TEST_IMAGE = os.path.join(IMAGES_DIR, "test.jpg")

# Каскад Хаара. У OpenCV 4.x він лежить у cv2.data.haarcascades,
# але в OpenCV 5.x ці XML-файли більше не постачаються з пакетом,
# тому за потреби завантажуємо його у локальну папку models/.
CASCADE_FILENAME = "haarcascade_frontalface_default.xml"
CASCADE_LOCAL = os.path.join(MODELS_DIR, CASCADE_FILENAME)
CASCADE_URL = (
    "https://raw.githubusercontent.com/opencv/opencv/4.x/"
    "data/haarcascades/haarcascade_frontalface_default.xml"
)

# Модель YuNet для OpenCV 5.x (файл зберігається через Git LFS,
# тому використовуємо media.githubusercontent.com)
YUNET_FILENAME = "face_detection_yunet_2023mar.onnx"
YUNET_LOCAL = os.path.join(MODELS_DIR, YUNET_FILENAME)
YUNET_URL = (
    "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/"
    "models/face_detection_yunet/face_detection_yunet_2023mar.onnx"
)

# Публічне групове фото: Сольвеївський конгрес 1927 (багато облич)
SOLVAY_URL = "https://upload.wikimedia.org/wikipedia/commons/6/6e/Solvay_conference_1927.jpg"
# Резервний варіант — класичний приклад OpenCV
LENA_URL = "https://raw.githubusercontent.com/opencv/opencv/4.x/samples/data/lena.jpg"

HEADERS = {"User-Agent": "Mozilla/5.0 (educational OpenCV lab)"}
TIMEOUT = 60


def download_bytes(url: str) -> bytes:
    """Завантажує файл за URL і повертає його вміст у байтах."""
    request = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(request, timeout=TIMEOUT) as response:
        return response.read()


def decode_image(data: bytes):
    """Перетворює байти у зображення OpenCV (BGR). Повертає None, якщо не вдалося."""
    array = np.frombuffer(data, dtype=np.uint8)
    return cv2.imdecode(array, cv2.IMREAD_COLOR)


def save_image(path: str, image) -> None:
    """Зберігає зображення, створюючи потрібні каталоги."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    # cv2.imwrite не працює з кириличними шляхами, тому кодуємо у пам'ять
    extension = os.path.splitext(path)[1]
    ok, buffer = cv2.imencode(extension, image)
    if not ok:
        raise RuntimeError(f"Не вдалося закодувати зображення: {path}")
    buffer.tofile(path)


def ensure_cascade() -> str:
    """Гарантує наявність XML-каскаду Хаара і повертає шлях до нього."""
    # Спочатку перевіряємо стандартний каталог OpenCV (є у версії 4.x)
    bundled = os.path.join(cv2.data.haarcascades, CASCADE_FILENAME)
    if os.path.exists(bundled):
        print(f"Каскад знайдено в OpenCV: {bundled}")
        return bundled

    # Якщо OpenCV 5.x не містить XML — завантажуємо його локально
    if not os.path.exists(CASCADE_LOCAL):
        print(f"Каскад відсутній у пакеті OpenCV, завантажуємо: {CASCADE_URL}")
        os.makedirs(MODELS_DIR, exist_ok=True)
        data = download_bytes(CASCADE_URL)
        with open(CASCADE_LOCAL, "wb") as cascade_file:
            cascade_file.write(data)
    print(f"Каскад: {CASCADE_LOCAL}")
    return CASCADE_LOCAL


def ensure_yunet() -> str:
    """Гарантує наявність ONNX-моделі YuNet і повертає шлях до неї."""
    if not os.path.exists(YUNET_LOCAL) or os.path.getsize(YUNET_LOCAL) < 100000:
        print(f"Завантажуємо модель YuNet: {YUNET_URL}")
        os.makedirs(MODELS_DIR, exist_ok=True)
        data = download_bytes(YUNET_URL)
        if len(data) < 100000:
            raise RuntimeError("Завантажений файл моделі занадто малий (можливо, LFS-заглушка)")
        with open(YUNET_LOCAL, "wb") as model_file:
            model_file.write(data)
    print(f"Модель YuNet: {YUNET_LOCAL}")
    return YUNET_LOCAL


def ensure_detector_model() -> None:
    """Готує модель, яку підтримує встановлена версія OpenCV."""
    if hasattr(cv2, "CascadeClassifier"):
        ensure_cascade()
        return
    print(
        f"OpenCV {cv2.__version__}: CascadeClassifier відсутній, "
        "готуємо модель YuNet."
    )
    ensure_yunet()


def make_lena_collage() -> "np.ndarray":
    """Завантажує lena.jpg і складає колаж із двох копій (2 обличчя)."""
    print("[резерв] Завантажуємо lena.jpg ...")
    image = decode_image(download_bytes(LENA_URL))
    if image is None:
        raise RuntimeError("Не вдалося прочитати lena.jpg")

    # Робимо горизонтальний колаж: [lena | lena]
    collage = np.hstack([image, image])
    return collage


def main() -> int:
    os.makedirs(IMAGES_DIR, exist_ok=True)

    try:
        ensure_detector_model()
    except Exception as error:  # noqa: BLE001
        print(f"[помилка] Не вдалося підготувати модель детектора: {error}")
        return 1

    image = None
    source = ""

    try:
        print(f"Завантажуємо групове фото: {SOLVAY_URL}")
        image = decode_image(download_bytes(SOLVAY_URL))
        if image is None:
            raise RuntimeError("Файл завантажено, але OpenCV не зміг його декодувати")
        source = "Solvay_conference_1927.jpg (Вікісховище)"
    except Exception as error:  # noqa: BLE001 — свідомий fallback
        print(f"[увага] Не вдалося взяти групове фото: {error}")
        try:
            image = make_lena_collage()
            source = "lena.jpg x2 (колаж, резервний варіант)"
        except Exception as fallback_error:  # noqa: BLE001
            print(f"[помилка] Резервний варіант теж не спрацював: {fallback_error}")
            return 1

    save_image(TEST_IMAGE, image)

    height, width = image.shape[:2]
    print(f"Джерело: {source}")
    print(f"Розмір зображення: {width}x{height}")
    print(f"Збережено: {TEST_IMAGE}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
