import tkinter as tk
from pathlib import Path
import sys
from time import perf_counter
from tkinter import filedialog, messagebox, ttk

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cm1.src.utils.ImageProcessing import ImageProcessing
from cm2.src.common.Detector import ShapeDetector
from cm3.common.Detector import ColorDetector


BIRD = ROOT / "cm1/img/bird.png"
PHOTO = ROOT / "cm1/img/william.jpg"
SCENE = ROOT / "cm1/img/bus_fight_frame.jpg"
SHAPES = ROOT / "cm3/imgs/shapes_002.jpg"
PEOPLE = ROOT / "detector/imgs/basketball.png"
VIDEO_TYPES = {".avi", ".m4v", ".mkv", ".mov", ".mp4", ".mpeg", ".mpg", ".webm"}


class Project:
    def __init__(self, window):
        self.window = window
        self.capture = None
        self.capture_job = None
        self.render_job = None
        self.image = None
        self.result = None
        self.frames = []
        self.photos = []
        self.corners = []
        self.processing = ImageProcessing("Project", str(BIRD))
        self.shapes = ShapeDetector()
        self.colors = ColorDetector()
        self.backdrop = cv2.imread(str(SCENE))
        self.bag_detector = None
        self.settings = {}
        self.masked_blend = tk.BooleanVar(master=window)
        self.modes = {
            "Fond HSV": (BIRD, self.background, (
                ("Teinte min.", 0, 179, 0), ("Teinte max.", 0, 179, 179),
                ("Saturation min.", 0, 255, 0), ("Saturation max.", 0, 255, 30),
                ("Valeur min.", 0, 255, 200), ("Valeur max.", 0, 255, 255),
            )),
            "Gris et histogramme": (PHOTO, self.histogram, ()),
            "Corrections et filtres": (PHOTO, self.adjust, (
                ("Luminosité", -100, 100, 0), ("Contraste (%)", 0, 200, 100),
                ("Teinte", -90, 90, 0), ("Saturation", -100, 100, 0),
                ("Valeur", -100, 100, 0), ("Rotation (°)", -180, 180, 0),
                ("Flou gaussien", 0, 10, 0), ("Flou médian", 0, 10, 0),
            )),
            "Fusion": (BIRD, self.blend, (("Opacité (%)", 0, 100, 65),)),
            "Perspective": (SCENE, self.perspective, ()),
            "Canny et morphologie": (SHAPES, self.edges, (
                ("Seuil bas", 0, 255, 50), ("Seuil haut", 0, 255, 150),
                ("Dilatation", 0, 5, 1), ("Érosion", 0, 5, 0),
            )),
            "Formes et couleurs": (SHAPES, self.classify, (
                ("Aire minimale", 0, 2000, 100),
            )),
            "Personnes HOG": (PEOPLE, self.people, ()),
            "Sacs YOLO": (SCENE, self.bags, (("Confiance (%)", 1, 100, 35),)),
        }

        window.title("Project · Traitement d’images")
        window.geometry("1100x650")
        window.minsize(850, 560)
        window.columnconfigure(1, weight=1)
        window.rowconfigure(1, weight=1)

        toolbar = ttk.Frame(window, padding=(12, 12, 12, 4))
        toolbar.grid(row=0, column=0, columnspan=2, sticky="ew")
        self.mode = ttk.Combobox(toolbar, state="readonly", values=list(self.modes), width=23)
        self.mode.current(0)
        self.mode.bind("<<ComboboxSelected>>", self.configure_mode)
        self.mode.pack(side="left", padx=(0, 16))
        for label, action in (
            ("Démo", self.load_demo),
            ("Ouvrir…", self.open_file),
            ("Webcam", lambda: self.open_capture(0)),
            ("Arrêter", self.stop_capture),
            ("Exporter…", self.export_result),
        ):
            ttk.Button(toolbar, text=label, command=action).pack(side="left", padx=3)

        self.controls = ttk.Frame(window, padding=12, width=216)
        self.controls.grid(row=1, column=0, sticky="ns")
        self.controls.grid_propagate(False)
        self.controls.columnconfigure(0, weight=1)
        self.preview = ttk.Frame(window, padding=8)
        self.preview.grid(row=1, column=1, sticky="nsew")
        self.preview.bind("<Configure>", lambda _: self.queue_render())
        self.source = "Démo"
        self.status = tk.StringVar()
        ttk.Label(window, textvariable=self.status, padding=(12, 6)).grid(
            row=2, column=0, columnspan=2, sticky="w"
        )
        window.bind("<Escape>", lambda _: self.stop_capture())
        window.protocol("WM_DELETE_WINDOW", self.close)
        self.configure_mode()

    def configure_mode(self, _event=None):
        for child in self.controls.winfo_children():
            child.destroy()
        specs = self.modes[self.mode.get()][2]
        controls = self.settings.setdefault(
            self.mode.get(), [initial for _, _, _, initial in specs]
        )
        for index, (label, low, high, _) in enumerate(specs):
            row = index * 2
            caption = ttk.Label(self.controls, text=f"{label}  {controls[index]}")
            caption.grid(row=row, column=0, sticky="w")
            slider = ttk.Scale(self.controls, from_=low, to=high)
            slider.set(controls[index])
            slider.configure(command=lambda value, i=index, title=label, output=caption:
                             self.change_parameter(i, title, output, value))
            slider.grid(row=row + 1, column=0, sticky="ew", pady=(1, 8))

        if self.mode.get() == "Fusion":
            ttk.Button(self.controls, text="Choisir la 2e image…", command=self.open_backdrop).grid(
                row=len(specs) * 2, column=0, sticky="ew"
            )
            ttk.Checkbutton(
                self.controls, text="Utiliser le masque HSV", variable=self.masked_blend,
                command=self.queue_render,
            ).grid(row=len(specs) * 2 + 1, column=0, sticky="w", pady=6)
        if self.mode.get() == "Perspective":
            ttk.Label(
                self.controls, text="Cliquez sur les quatre coins dans l’ordre : haut gauche, "
                "haut droit, bas droit, bas gauche.", wraplength=185,
            ).grid(row=0, column=0, sticky="w")
            ttk.Button(self.controls, text="Effacer les points", command=self.reset_corners).grid(
                row=1, column=0, sticky="ew", pady=6
            )
        if self.mode.get() == "Sacs YOLO":
            ttk.Button(self.controls, text="Charger un modèle…", command=self.load_bag_model).grid(
                row=len(specs) * 2, column=0, sticky="ew"
            )
        if self.source == "Démo":
            self.load_demo()
        else:
            self.queue_render()

    def change_parameter(self, index, label, caption, value):
        rounded = round(float(value))
        self.settings[self.mode.get()][index] = rounded
        caption.configure(text=f"{label}  {rounded}")
        self.queue_render()

    def load_demo(self):
        path = self.modes[self.mode.get()][0]
        self.open_image(path, demo=True)

    def open_file(self):
        filename = filedialog.askopenfilename()
        if not filename:
            return
        path = Path(filename)
        if path.suffix.lower() in VIDEO_TYPES:
            self.open_capture(str(path))
        else:
            self.open_image(path)

    @staticmethod
    def read_image(path):
        image = cv2.imread(str(path))
        if image is None:
            messagebox.showerror("Image", f"Impossible de lire {path}")
        return image

    def open_image(self, path, *, demo=False):
        image = self.read_image(path)
        if image is not None:
            self.stop_capture()
            self.corners.clear()
            self.image = image
            self.source = "Démo" if demo else path.name
            self.queue_render()

    def open_backdrop(self):
        filename = filedialog.askopenfilename()
        if filename:
            backdrop = self.read_image(filename)
            if backdrop is not None:
                self.backdrop = backdrop
                self.queue_render()

    def open_capture(self, source):
        self.stop_capture()
        capture = cv2.VideoCapture(source)
        if not capture.isOpened():
            capture.release()
            messagebox.showerror("Vidéo", f"Impossible d’ouvrir {source}.")
            return
        self.capture = capture
        self.corners.clear()
        fps = capture.get(cv2.CAP_PROP_FPS)
        self.frame_delay = round(1000 / fps) if 1 <= fps <= 120 else 33
        self.source = "Webcam" if isinstance(source, int) else Path(source).name
        self.read_frame()

    def read_frame(self):
        self.capture_job = None
        started = perf_counter()
        success, frame = self.capture.read()
        if not success:
            self.stop_capture()
            self.status.set(f"{self.source} · Fin de la capture")
            return
        self.image = frame
        if self.render_job is not None:
            self.window.after_cancel(self.render_job)
        self.render()
        elapsed = round(1000 * (perf_counter() - started))
        if self.capture is not None:
            self.capture_job = self.window.after(max(8, self.frame_delay - elapsed), self.read_frame)

    def stop_capture(self):
        if self.capture_job is not None:
            self.window.after_cancel(self.capture_job)
            self.capture_job = None
        if self.capture is not None:
            self.capture.release()
            self.capture = None

    def close(self):
        self.stop_capture()
        self.window.destroy()

    def queue_render(self):
        if self.render_job is None:
            self.render_job = self.window.after(16, self.render)

    def render(self):
        self.render_job = None
        if self.image is None:
            return
        process = self.modes[self.mode.get()][1]
        try:
            panels = process(self.image, *self.settings[self.mode.get()])
        except (cv2.error, RuntimeError, ValueError) as error:
            self.stop_capture()
            self.result = None
            self.status.set("Le traitement a échoué.")
            self.display([("Original", self.image)])
            messagebox.showerror("Traitement", str(error))
            return
        self.result = panels[-1][1] if panels else None
        original = self.image
        status = f"{self.source} · {original.shape[1]} × {original.shape[0]}"
        if self.mode.get() == "Perspective":
            original = original.copy()
            for corner in self.corners:
                cv2.circle(original, corner, 5, (0, 200, 255), -1)
            status += f" · {len(self.corners)}/4 points"
            if len(self.corners) == 4 and not panels:
                status += " · Quadrilatère invalide. Effacez les points pour recommencer."
        elif not panels:
            status = "Chargez un modèle YOLO entraîné au format .pt."
        self.status.set(status)
        self.display([("Original", original), *panels])

    def display(self, panels):
        if len(panels) != len(self.frames):
            for frame in self.frames:
                frame.destroy()
            self.frames = []
            for _ in panels:
                frame = ttk.LabelFrame(self.preview, padding=5, width=1, height=1)
                frame.pack(side="left", fill="both", expand=True, padx=4)
                frame.pack_propagate(False)
                label = ttk.Label(frame, anchor="center")
                label.pack(fill="both", expand=True)
                if not self.frames:
                    label.bind("<Button-1>", self.select_corner)
                self.frames.append(frame)

        width = max(1, self.preview.winfo_width() // len(panels) - 36)
        height = max(1, self.preview.winfo_height() - 50)
        self.photos = []
        for frame, (title, image) in zip(self.frames, panels):
            h, w = image.shape[:2]
            scale = min(width / w, height / h)
            interpolation = cv2.INTER_NEAREST if image.ndim == 2 else cv2.INTER_AREA
            thumbnail = cv2.resize(
                image, (max(1, round(w * scale)), max(1, round(h * scale))),
                interpolation=interpolation,
            )
            conversion = cv2.COLOR_GRAY2RGB if thumbnail.ndim == 2 else cv2.COLOR_BGR2RGB
            rgb = cv2.cvtColor(thumbnail, conversion)
            h, w = rgb.shape[:2]
            data = f"P6\n{w} {h}\n255\n".encode() + rgb.tobytes()
            photo = tk.PhotoImage(data=data, format="PPM")
            self.photos.append(photo)
            frame.configure(text=title)
            frame.winfo_children()[0].configure(image=photo)

    def export_result(self):
        if self.result is None:
            return
        result = self.result
        filename = filedialog.asksaveasfilename(
            defaultextension=".png", filetypes=[("Image PNG", "*.png")]
        )
        if filename:
            try:
                if not cv2.imwrite(filename, result):
                    raise OSError(f"Impossible d’enregistrer {filename}.")
            except (cv2.error, OSError) as error:
                messagebox.showerror("Export", str(error))

    def background(self, image, h_min, h_max, s_min, s_max, v_min, v_max):
        result, foreground = self.processing.remove_bg_by_color(
            (h_min, s_min, v_min), (h_max, s_max, v_max), image, clean_mask=True
        )
        mask = cv2.bitwise_not(foreground[:, :, 0])
        return [("Masque du fond", mask), ("Fond retiré", result)]

    @staticmethod
    def histogram(image):
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        counts = cv2.calcHist([gray], [0], None, [256], [0, 256]).ravel()
        heights = np.rint(200 * counts / counts.max()).astype(int)
        chart = np.full((235, 280, 3), 255, dtype=np.uint8)
        for value, height in enumerate(heights):
            cv2.line(chart, (12 + value, 210), (12 + value, 210 - height), (100, 80, 40))
        cv2.putText(chart, "0", (12, 228), cv2.FONT_HERSHEY_SIMPLEX, .4, (40, 40, 40), 1)
        cv2.putText(chart, "255", (244, 228), cv2.FONT_HERSHEY_SIMPLEX, .4, (40, 40, 40), 1)
        return [("Histogramme", chart), ("Niveaux de gris", gray)]

    def adjust(self, image, light, contrast, hue, saturation, value, angle, gaussian, median):
        result = self.processing.contrast_brightness(contrast / 100, light, image)
        result = self.processing.hue_saturation_value(hue, saturation, value, result)
        result = self.processing.blur((2 * gaussian + 1,) * 2, result)
        result = self.processing.median_blur(2 * median + 1, result)
        result = self.processing.rotate(angle, result)
        return [("Corrections", result)]

    def blend(self, image, opacity):
        result = self.processing.blend(self.backdrop, opacity / 100, image)
        if self.masked_blend.get():
            hsv = self.settings["Fond HSV"]
            _, foreground = self.processing.remove_bg_by_color(
                tuple(hsv[::2]), tuple(hsv[1::2]), image, clean_mask=True
            )
            backdrop = cv2.resize(self.backdrop, image.shape[1::-1])
            result = self.processing.blend_with_mask(result, foreground, backdrop)
        return [("Fusion", result)]

    def reset_corners(self):
        self.corners.clear()
        self.queue_render()

    def select_corner(self, event):
        if self.mode.get() != "Perspective" or len(self.corners) == 4 or not self.photos:
            return
        photo = self.photos[0]
        x = event.x - (event.widget.winfo_width() - photo.width()) // 2
        y = event.y - (event.widget.winfo_height() - photo.height()) // 2
        if 0 <= x < photo.width() and 0 <= y < photo.height():
            height, width = self.image.shape[:2]
            self.corners.append((x * width // photo.width(), y * height // photo.height()))
            self.queue_render()

    def perspective(self, image):
        if len(self.corners) < 4:
            return []
        corners = np.float32(self.corners)
        if not cv2.isContourConvex(corners):
            return []
        tl, tr, br, bl = corners
        width = max(1, round(max(np.linalg.norm(tr - tl), np.linalg.norm(br - bl))))
        height = max(1, round(max(np.linalg.norm(bl - tl), np.linalg.norm(br - tr))))
        return [("Perspective redressée", self.processing.perspective_warp(corners, width, height, image))]

    @staticmethod
    def edges(image, lower, upper, dilation, erosion):
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 1), lower, upper)
        kernel = np.ones((3, 3), np.uint8)
        result = cv2.dilate(edges, kernel, iterations=dilation)
        result = cv2.erode(result, kernel, iterations=erosion)
        return [("Canny", edges), ("Morphologie", result)]

    def classify(self, image, min_area):
        outline = self.shapes.pre_processing(image)
        contours, _ = cv2.findContours(outline, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        result = image.copy()
        for contour in contours:
            if cv2.contourArea(contour) < min_area:
                continue
            shape, _, _, _ = self.shapes.detect(contour)
            color_mask = np.zeros_like(outline)
            cv2.drawContours(color_mask, [contour], -1, 255, cv2.FILLED)
            color, _ = self.colors.get_color_label(hsv, color_mask)
            x, y, _, _ = self.shapes.get_bounding_rect(contour)
            cv2.drawContours(result, [contour], -1, (80, 160, 20), 2)
            position = (x, max(16, y - 5))
            label = f"{shape} / {color}"
            cv2.putText(result, label, position, cv2.FONT_HERSHEY_SIMPLEX, .5, (10, 10, 10), 3)
            cv2.putText(result, label, position, cv2.FONT_HERSHEY_SIMPLEX, .5, (255, 255, 255), 1)
        return [("Contours et couleurs", result)]

    @staticmethod
    def people(image):
        from detector.human_detector import PROC_WIDTH, hog, human_detection

        height, width = image.shape[:2]
        scale = min(1.0, PROC_WIDTH / width)
        min_width, min_height = hog.winSize
        if round(width * scale) < min_width or round(height * scale) < min_height:
            return [("Image trop petite pour HOG", image)]
        return [("Détection de personnes", human_detection(image))]

    def load_bag_model(self):
        path = filedialog.askopenfilename(filetypes=[("Modèle YOLO", "*.pt")])
        if not path:
            return
        sys.path.insert(0, str(ROOT / "trash_bags"))
        try:
            from trash_bags.detect import YOLO, detect_bags, draw

            model = YOLO(path)
        except Exception as error:
            messagebox.showerror("Modèle YOLO", str(error))
            return
        finally:
            sys.path.pop(0)
        self.bag_detector = (model, detect_bags, draw)
        self.queue_render()

    def bags(self, image, confidence):
        if self.bag_detector is None:
            return []
        model, detect, draw = self.bag_detector
        return [("Détection de sacs", draw(image, detect(model, image, confidence / 100)))]


if __name__ == "__main__":
    root = tk.Tk()
    project = Project(root)
    root.mainloop()
