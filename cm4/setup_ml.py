from hashlib import file_digest
from importlib.metadata import distribution
from pathlib import Path
from shutil import copyfileobj
from tempfile import TemporaryDirectory
from urllib.request import urlopen

from cm4 import DEFAULT_WEIGHTS


MODEL_URL = (
    "https://github.com/ayoolaolafenwa/PixelLib/releases/download/1.1/"
    "deeplabv3_xception_tf_dim_ordering_tf_kernels.h5"
)
MODEL_SHA256 = "5b29260c95bcc5e7e8b29fc89c87474c4cda1ac5ae085b7bec6a36f086d912c1"


def patch_pixellib():
    package = distribution("pixellib")
    if package.version != "0.7.1":
        raise SystemExit("Ce correctif est prévu pour PixelLib 0.7.1.")
    replace_imports = (
        ("from tensorflow.python.keras.utils.layer_utils import get_source_inputs",
         "from tensorflow.keras.utils import get_source_inputs"),
        ("from tensorflow.python.keras", "from tensorflow.keras"),
    )
    normalize_input = (("image = np.array(Image.open(image_path))",
                        'image = np.array(Image.open(image_path).convert("RGB"))'),)
    patch_source(Path(package.locate_file("pixellib/semantic/deeplab.py")), replace_imports)
    patch_source(Path(package.locate_file("pixellib/tune_bg/__init__.py")), normalize_input)


def patch_source(source, replacements):
    original = source.read_text(encoding="utf-8")
    updated = original
    for old, new in replacements:
        updated = updated.replace(old, new)
    if updated != original:
        with TemporaryDirectory(dir=source.parent) as temp:
            replacement = Path(temp) / source.name
            replacement.write_text(updated, encoding="utf-8")
            replacement.replace(source)


def model_digest(path):
    with path.open("rb") as file:
        return file_digest(file, "sha256").hexdigest()


def install_weights():
    if DEFAULT_WEIGHTS.is_file() and model_digest(DEFAULT_WEIGHTS) == MODEL_SHA256:
        return
    print("Téléchargement des poids DeepLabv3+ (166 Mo)…", flush=True)
    DEFAULT_WEIGHTS.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=DEFAULT_WEIGHTS.parent) as temp:
        download = Path(temp) / DEFAULT_WEIGHTS.name
        with urlopen(MODEL_URL, timeout=60) as response, download.open("wb") as file:
            copyfileobj(response, file)
        if model_digest(download) != MODEL_SHA256:
            raise SystemExit("La somme SHA-256 des poids téléchargés est incorrecte.")
        download.replace(DEFAULT_WEIGHTS)


if __name__ == "__main__":
    patch_pixellib()
    install_weights()
    print(f"Poids disponibles dans {DEFAULT_WEIGHTS}")
