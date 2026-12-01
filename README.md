from PIL import Image

def check_image(fn):
    """Проверяет, что файл открывается и имеет 3 (RGB) или 4 (RGBA) канала."""
    try:
        with Image.open(fn) as img:
            img.verify()  # проверка целостности
        # Открываем заново, т.к. после verify() объект может быть закрыт
        with Image.open(fn) as img:
            if img.mode not in ('RGB', 'RGBA'):
                return False
            img = img.convert('RGB')  # принудительно приводим к RGB
        return True
    except Exception:
        return False

def check_image_dir(dir_path):
    bad_files = 0
    for fn in glob.glob(dir_path):
        if not check_image(fn):
            print(f"Удалён битый/некорректный файл: {fn}")
            os.remove(fn)
            bad_files += 1
    print(f"Удалено файлов: {bad_files}")
