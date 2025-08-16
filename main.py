import numpy as np
import cv2
import os
import re
from pathlib import Path

def parse_size_from_filename(filename: str):
    """
    Извлекает размер изображения (width, height) из имени файла вида *_w<width>h<height>_*.raw
    """
    match = re.search(r"_w(\d+)h(\d+)_", filename)
    if not match:
        raise ValueError(f"Не удалось определить размер из имени файла: {filename}")
    width, height = int(match.group(1)), int(match.group(2))
    return width, height

def load_raw_12bit_color(path, width, height, bayer_pattern=cv2.COLOR_BayerBG2BGR):
    """Загрузка 12-битного цветного RAW (Bayer) и преобразование в 16-бит RGB."""
    data = np.fromfile(path, dtype=np.uint16)
    if data.size != width * height:
        raise ValueError(f"{path}: ожидал {width*height} пикселей, получил {data.size}")

    raw_image = data.reshape((height, width))

    # 12 бит → 16 бит (сдвигаем влево, чтобы занять всё 16-битное слово)
    raw_norm = np.clip(raw_image, 0, 4095) << 4

    # демозаика (Bayer → RGB, 16-бит)
    rgb16 = cv2.cvtColor(raw_norm, bayer_pattern)

    return rgb16  # dtype=uint16

def crop_two_objects(img, padding=20):
    """Находит 2 объекта и обрезает минимальный bbox вокруг них с отступом."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # для 16-битного изображения порог надо нормализовать
    _, thresh = cv2.threshold(gray, 0, 65535, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    contours, _ = cv2.findContours((thresh > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return img

    contours = sorted(contours, key=cv2.contourArea, reverse=True)[:2]

    x_min = min([cv2.boundingRect(c)[0] for c in contours])
    y_min = min([cv2.boundingRect(c)[1] for c in contours])
    x_max = max([cv2.boundingRect(c)[0] + cv2.boundingRect(c)[2] for c in contours])
    y_max = max([cv2.boundingRect(c)[1] + cv2.boundingRect(c)[3] for c in contours])

    x_min = max(0, x_min - padding)
    y_min = max(0, y_min - padding)
    x_max = min(img.shape[1], x_max + padding)
    y_max = min(img.shape[0], y_max + padding)

    return img[y_min:y_max, x_min:x_max]

def process_raw_to_png(raw_path, output_full, output_cropped, padding=20, bayer_pattern=cv2.COLOR_BayerBG2BGR):
    width, height = parse_size_from_filename(os.path.basename(raw_path))
    img16 = load_raw_12bit_color(raw_path, width, height, bayer_pattern=bayer_pattern)

    # сохраняем полное изображение (16-бит PNG)
    cv2.imwrite(output_full, img16)

    # сохраняем обрезанное
    cropped = crop_two_objects(img16, padding=padding)
    cv2.imwrite(output_cropped, cropped)

def process_folder(input_folder, output_folder="results", padding=20, bayer_pattern=cv2.COLOR_BayerBG2BGR):
    """
    Обрабатывает все .raw файлы в папке:
    - необрезанные сохраняет в results/full/
    - обрезанные сохраняет в results/cropped/
    """
    input_path = Path(input_folder)
    out_full = Path(output_folder) / "full"
    out_cropped = Path(output_folder) / "cropped"

    out_full.mkdir(parents=True, exist_ok=True)
    out_cropped.mkdir(parents=True, exist_ok=True)

    raw_files = list(input_path.glob("*.raw"))
    if not raw_files:
        print("Файлы .raw не найдены")
        return

    for raw_file in raw_files:
        out_file_full = out_full / (raw_file.stem + ".png")
        out_file_cropped = out_cropped / (raw_file.stem + ".png")

        try:
            process_raw_to_png(
                str(raw_file),
                str(out_file_full),
                str(out_file_cropped),
                padding=padding,
                bayer_pattern=bayer_pattern
            )
            print(f"[OK] {raw_file.name} → full:{out_file_full.name}, cropped:{out_file_cropped.name}")
        except Exception as e:
            print(f"[ERROR] {raw_file.name}: {e}")

# Пример использования:
process_folder("raw_images", "results", padding=20)
