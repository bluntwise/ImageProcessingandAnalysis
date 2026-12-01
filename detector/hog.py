"""Détecteur d'objets HOG + SVM linéaire (Dalal & Triggs), générique.

- `HOGDetector.people()` : détecteur de piétons pré-entraîné fourni par OpenCV.
- `HOGDetector(win_size, label=...).train(positifs, negatifs)` : entraîne un SVM
  linéaire sur une autre classe d'objets, puis `save()` / `load()` pour le réutiliser.

Lancement (depuis la racine du dépôt) :
    .venv/bin/python detector/hog.py detect detector/imgs/basketball.png
    .venv/bin/python detector/hog.py detect 0                      # webcam
    .venv/bin/python detector/hog.py train pos/ neg/ -o voiture.npz --win 96 48 --label voiture
    .venv/bin/python detector/hog.py detect image.jpg --model voiture.npz

Nécessite opencv-contrib-python : depuis OpenCV 5, HOGDescriptor et cv2.ml ne
sont plus dans le paquet opencv-python de base.
"""

import argparse
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".ppm", ".pgm", ".tif", ".tiff", ".webp"}


@dataclass
class Detection:
    x: int
    y: int
    w: int
    h: int
    score: float
    label: str

    @property
    def box(self):
        return self.x, self.y, self.w, self.h


class HOGDetector:
    """Fenêtre glissante multi-échelle : descripteur HOG puis score d'un SVM linéaire.

    Paramètres HOG de Dalal & Triggs : cellules 8x8, blocs 16x16 (2x2 cellules)
    décalés de 8 px, 9 orientations. Seule la taille de fenêtre change selon l'objet :
    elle doit avoir les proportions de l'objet et être un multiple de 8.
    """

    def __init__(self, win_size=(64, 128), coef=None, label="objet",
                 block_size=(16, 16), block_stride=(8, 8), cell_size=(8, 8), nbins=9):
        self.win_size = tuple(int(v) for v in win_size)
        self.label = label
        self.hog = cv2.HOGDescriptor(self.win_size, block_size, block_stride, cell_size, nbins)
        self.coef = None
        if coef is not None:
            self.set_coef(coef)

    # --- Modèles ---------------------------------------------------------------

    @classmethod
    def people(cls):
        """Détecteur de piétons d'OpenCV (fenêtre 64x128, entraîné sur INRIA Person)."""
        return cls((64, 128), cv2.HOGDescriptor_getDefaultPeopleDetector(), label="person")

    def set_coef(self, coef):
        """coef = [w_1 ... w_n, b] : score(x) = w.x + b, positif si l'objet est présent."""
        coef = np.asarray(coef, np.float32).ravel()
        expected = self.hog.getDescriptorSize() + 1
        if coef.size != expected:
            raise ValueError(f"SVM de taille {coef.size}, attendu {expected} pour une fenêtre {self.win_size}")
        self.coef = coef
        self.hog.setSVMDetector(coef)

    def save(self, path):
        if self.coef is None:
            raise RuntimeError("Aucun modèle à enregistrer : appeler train() d'abord")
        np.savez(path, win_size=np.array(self.win_size), coef=self.coef, label=np.array(self.label))

    @classmethod
    def load(cls, path):
        data = np.load(path)
        return cls(tuple(data["win_size"]), data["coef"], label=str(data["label"]))

    # --- Détection ---------------------------------------------------------------

    def detect(self, image, hit_threshold=0.0, win_stride=(8, 8), padding=(8, 8),
               scale=1.05, nms_threshold=0.3):
        """Renvoie la liste des `Detection` après suppression des non-maxima (NMS).

        hit_threshold : seuil sur le score SVM ; l'augmenter réduit les fausses alarmes.
        scale : facteur entre deux niveaux de la pyramide (plus proche de 1 = plus lent, plus fin).
        """
        if self.coef is None:
            raise RuntimeError("Aucun SVM chargé : utiliser people(), load() ou train()")
        boxes, scores = self.hog.detectMultiScale(
            image, hitThreshold=hit_threshold, winStride=win_stride,
            padding=padding, scale=scale, groupThreshold=0)
        if len(boxes) == 0:
            return []
        boxes = [list(map(int, b)) for b in boxes]
        scores = np.asarray(scores, np.float32).ravel()
        keep = cv2.dnn.NMSBoxes(boxes, scores.tolist(), float(hit_threshold), nms_threshold)
        dets = [Detection(*boxes[i], float(scores[i]), self.label) for i in np.ravel(keep)]
        return sorted(dets, key=lambda d: d.score, reverse=True)

    def score(self, patch):
        """Score SVM d'une imagette (redimensionnée à la taille de la fenêtre)."""
        return float(self._features([patch]) @ self.coef[:-1] + self.coef[-1])


    def _features(self, patches):
        w, h = self.win_size
        feats = [self.hog.compute(cv2.resize(p, (w, h), interpolation=cv2.INTER_AREA)).ravel()
                 for p in patches]
        return np.array(feats, np.float32)

    def _random_crops(self, images, per_image, rng):
        w, h = self.win_size
        crops = []
        for img in images:
            for _ in range(per_image):
                s = rng.uniform(1.0, max(1.0, min(img.shape[1] / w, img.shape[0] / h)))
                cw, ch = int(w * s), int(h * s)
                if cw > img.shape[1] or ch > img.shape[0]:
                    continue
                x = rng.integers(0, img.shape[1] - cw + 1)
                y = rng.integers(0, img.shape[0] - ch + 1)
                crops.append(img[y:y + ch, x:x + cw])
        return crops

    def _fit(self, pos, neg, C):
        X = np.vstack([pos, neg])
        y = np.hstack([np.ones(len(pos)), -np.ones(len(neg))]).astype(np.int32)
        svm = cv2.ml.SVM_create()
        svm.setType(cv2.ml.SVM_C_SVC)
        svm.setKernel(cv2.ml.SVM_LINEAR)
        svm.setC(C)
        svm.setTermCriteria((cv2.TERM_CRITERIA_MAX_ITER + cv2.TERM_CRITERIA_EPS, 10000, 1e-6))
        svm.train(X, cv2.ml.ROW_SAMPLE, y)
        w = svm.getSupportVectors()[0]
        rho, _, _ = svm.getDecisionFunction(0)
        coef = np.append(w, -rho).astype(np.float32)
        # La convention de signe d'OpenCV dépend de l'ordre des classes :
        # on l'oriente pour que les positifs aient un score > 0
        if np.mean(pos @ coef[:-1] + coef[-1]) < 0:
            coef = -coef
        return coef

    def train(self, positives, negatives, neg_per_image=10, hard_negative_rounds=1,
              C=0.01, seed=0, verbose=True):
        """Entraîne le SVM.

        positives : imagettes centrées sur l'objet (recadrées, mêmes proportions que win_size).
        negatives : images quelconques SANS l'objet ; on y prend des fenêtres au hasard.
        hard_negative_rounds : passes de « hard negative mining » : on lance le détecteur
        sur les négatifs et on réapprend avec ses fausses détections.
        """
        rng = np.random.default_rng(seed)
        positives = list(positives)
        negatives = list(negatives)
        if not positives or not negatives:
            raise ValueError("Il faut au moins une image positive et une négative")

        # Miroir horizontal : double les positifs à moindre coût
        pos = self._features(positives + [cv2.flip(p, 1) for p in positives])
        neg = self._features(self._random_crops(negatives, neg_per_image, rng))
        if verbose:
            print(f"Entraînement : {len(pos)} positifs, {len(neg)} négatifs")
        self.set_coef(self._fit(pos, neg, C))

        for r in range(hard_negative_rounds):
            hard = []
            for img in negatives:
                for d in self.detect(img, nms_threshold=0.5):
                    hard.append(img[d.y:d.y + d.h, d.x:d.x + d.w])
            if not hard:
                break
            neg = np.vstack([neg, self._features(hard)])
            if verbose:
                print(f"Hard negatives, passe {r + 1} : +{len(hard)} fausses détections")
            self.set_coef(self._fit(pos, neg, C))
        return self


# --- Utilitaires ---------------------------------------------------------------------

def draw(image, detections, color=(0, 255, 0)):
    """Encadre chaque détection, numérotée comme dans le cours : person-1, person-2..."""
    out = image.copy() if image.ndim == 3 else cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    for i, d in enumerate(detections, start=1):
        cv2.rectangle(out, (d.x, d.y), (d.x + d.w, d.y + d.h), color, 2)
        cv2.putText(out, f"{d.label}-{i} ({d.score:.2f})", (d.x, max(12, d.y - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
    return out



_people = None


def human_detection(image, detector=None, hit_threshold=0.0):
    """Renvoie l'image annotée (version du CM : detectMultiScale, winStride=(8, 8))."""
    global _people
    if detector is None:
        _people = _people or HOGDetector.people()
        detector = _people
    return draw(image, detector.detect(image, hit_threshold=hit_threshold, win_stride=(8, 8)))


def human_detection_from_video(source=0, detector=None, hit_threshold=0.0):
    """Détection image par image sur une vidéo ou une webcam ; Échap pour quitter."""
    cap = cv2.VideoCapture(source)
    success, image = cap.read()
    while success:
        cv2.imshow("Human Detection from Video", human_detection(image, detector, hit_threshold))
        if cv2.waitKey(5) & 0xFF == 27:
            break
        success, image = cap.read()
    cap.release()
    cv2.destroyAllWindows()


def load_images(folder):
    paths = sorted(p for p in Path(folder).rglob("*") if p.suffix.lower() in IMG_EXTS)
    images = [cv2.imread(str(p)) for p in paths]
    return [img for img in images if img is not None]


def resize_to_width(image, width):
    """Redimensionne à `width` px de large ; renvoie l'image et le facteur appliqué."""
    if not width or image.shape[1] == width:
        return image, 1.0
    f = width / image.shape[1]
    return cv2.resize(image, None, fx=f, fy=f), f


def run_detection(detector, frame, args):
    small, f = resize_to_width(frame, args.width)
    dets = detector.detect(small, hit_threshold=args.threshold, scale=args.scale)
    for d in dets:  # coordonnées ramenées à l'image d'origine
        d.x, d.y, d.w, d.h = (int(round(v / f)) for v in d.box)
    return dets


def cmd_detect(args):
    detector = HOGDetector.people() if args.model == "people" else HOGDetector.load(args.model)
    src = args.source
    path = Path(src)

    if path.suffix.lower() in IMG_EXTS:
        img = cv2.imread(str(path))
        if img is None:
            raise SystemExit(f"Image introuvable : {path}")
        dets = run_detection(detector, img, args)
        for d in dets:
            print(f"{d.label} score={d.score:.2f} box={d.box}")
        print(f"{len(dets)} détection(s)")
        result = draw(img, dets)
        out = Path(args.out) if args.out else path.with_name(f"{path.stem}_hog{path.suffix}")
        cv2.imwrite(str(out), result)
        print(f"Résultat : {out}")
        if not args.no_show:
            cv2.imshow("HOG", result)
            cv2.waitKey(0)
            cv2.destroyAllWindows()
        return

    # Vidéo ou webcam (un entier = index de caméra) : q ou Échap pour quitter.
    # Même boucle que human_detection_from_video, avec --width / --threshold en plus.
    cap = cv2.VideoCapture(int(src) if src.isdigit() else src)
    if not cap.isOpened():
        raise SystemExit(f"Impossible d'ouvrir : {src}")
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        cv2.imshow("HOG", draw(frame, run_detection(detector, frame, args)))
        if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
            break
    cap.release()
    cv2.destroyAllWindows()


def cmd_train(args):
    pos, neg = load_images(args.positives), load_images(args.negatives)
    detector = HOGDetector(tuple(args.win), label=args.label)
    detector.train(pos, neg, neg_per_image=args.neg_per_image,
                   hard_negative_rounds=args.hard_rounds, C=args.C)
    detector.save(args.out)
    print(f"Modèle enregistré : {args.out}")


def main():
    parser = argparse.ArgumentParser(description="Détection d'objets HOG + SVM linéaire")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("detect", help="détecter dans une image, une vidéo ou la webcam")
    p.add_argument("source", help="image, vidéo, ou index de webcam (0)")
    p.add_argument("--model", default="people", help="'people' ou fichier .npz entraîné")
    p.add_argument("--threshold", type=float, default=0.0, help="seuil sur le score SVM")
    p.add_argument("--scale", type=float, default=1.05, help="pas de la pyramide d'échelles")
    p.add_argument("--width", type=int, default=0,
                   help="redimensionner à cette largeur avant détection (0 = taille d'origine)")
    p.add_argument("--out", help="image de sortie (défaut : <nom>_hog.<ext>)")
    p.add_argument("--no-show", action="store_true", help="ne pas ouvrir de fenêtre")
    p.set_defaults(func=cmd_detect)

    t = sub.add_parser("train", help="entraîner un détecteur pour une nouvelle classe")
    t.add_argument("positives", help="dossier d'imagettes contenant l'objet, recadrées")
    t.add_argument("negatives", help="dossier d'images sans l'objet")
    t.add_argument("-o", "--out", required=True, help="fichier .npz de sortie")
    t.add_argument("--win", type=int, nargs=2, default=(64, 128), metavar=("W", "H"),
                   help="taille de fenêtre, multiples de 8 (défaut 64 128)")
    t.add_argument("--label", default="objet")
    t.add_argument("--neg-per-image", type=int, default=10)
    t.add_argument("--hard-rounds", type=int, default=1)
    t.add_argument("-C", type=float, default=0.01, help="régularisation du SVM")
    t.set_defaults(func=cmd_train)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
