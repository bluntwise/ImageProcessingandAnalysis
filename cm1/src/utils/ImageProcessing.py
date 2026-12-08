import cv2
import numpy as np

class ImageProcessing(object):

    def __init__(self, window_name, image_name):
        self.window_name = window_name
        self.image_name = image_name
        self.image = cv2.imread(image_name)


    def show_image(self, title=None, image=None):
        if image is None:
            image = self.image
        if title is None:
            title = self.window_name
        cv2.imshow(title, image)

    def crop(self,pt_first, pt_second, image=None):
        if image is None:
            image = self.image
        
        x_tl, y_tl = pt_first
        x_br, y_br = pt_second

        if x_tl > x_br:
            x_tl, x_br = x_br, x_tl
        if y_tl > y_br:
            y_tl, y_br = y_br, y_tl
        
        cropped = image[y_tl:y_br, x_tl:x_br]

        return cropped

    def rotate(self, angle, image=None, scale=1.0):
        if image is None:
            image = self.image
        
        h, w = image.shape[:2]

        center = (w/2, h/2)

        rot_mat = cv2.getRotationMatrix2D(center, angle, scale)
        
        rotated_image = cv2.warpAffine(image, rot_mat, (w,h))
        
        return rotated_image
        
    def contrast_brightness(self, contrast, brightness, image=None):
        if image is None:
            image = self.image

        zeros = np.zeros(image.shape, dtype=image.dtype)
        contrast_image = cv2.addWeighted(image, contrast, zeros, 0, brightness)

        return contrast_image

    def hue_saturation_value(self, h, s, v, image=None):
        if image is None:
            image = self.image
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        h_channel, s_channel, v_channel = cv2.split(hsv)

        zeros = np.zeros(h_channel.shape, dtype=h_channel.dtype)

        h_channel = cv2.addWeighted(h_channel, 1, zeros, 0, h)
        s_channel = cv2.addWeighted(s_channel, 1, zeros, 0, s)
        v_channel = cv2.addWeighted(v_channel, 1, zeros, 0, v)
        



        merged = cv2.merge((h_channel, s_channel, v_channel))
        return cv2.cvtColor(merged, cv2.COLOR_HSV2BGR)
    
    def blend(self, blend, alpha, image=None):

        if image is None:
            image = self.image

        blend = cv2.resize(blend, (image.shape[1], image.shape[0]))
        blended = cv2.addWeighted(image, alpha, blend, 1-alpha, 0)

        return blended

    def remove_bg_by_color(self, hsv_lower, hsv_upper, image=None, *, clean_mask=False):
        """Retire les pixels dans la plage HSV et renvoie le résultat et le masque BGR."""
        if image is None:
            image = self.image

        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        mask = cv2.bitwise_not(cv2.inRange(hsv, hsv_lower, hsv_upper))
        if clean_mask:
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

        bg_removed = cv2.bitwise_and(image, image, mask=mask)
        return bg_removed, cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)

    def remove_background_by_contour(
        self, gs_blur=3, canny_lower=103, canny_upper=153, dilate_iter=1, erode_iter=1, image=None
    ):
        """Renvoie l'image détourée et le masque du fond en niveaux de gris."""
        if image is None:
            image = self.image

        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, canny_lower, canny_upper)
        edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, None)

        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        foreground = np.zeros_like(gray)
        for contour in contours:
            cv2.drawContours(foreground, [contour], -1, 255, cv2.FILLED)

        foreground = cv2.dilate(foreground, None, iterations=dilate_iter)
        foreground = cv2.erode(foreground, None, iterations=erode_iter)
        foreground = self.blur((max(1, gs_blur),) * 2, foreground)

        alpha = cv2.cvtColor(foreground, cv2.COLOR_GRAY2BGR)
        result = cv2.multiply(image, alpha, scale=1 / 255)
        return result, cv2.bitwise_not(foreground)

    def remove_background_by_mask(self, mask, image=None):
        """Le blanc du masque d'entrée indique les pixels à conserver."""
        if image is None:
            image = self.image
        if mask.ndim == 3:
            mask = cv2.cvtColor(mask, cv2.COLOR_BGR2GRAY)
        if mask.shape != image.shape[:2]:
            raise ValueError("Le masque et l’image doivent avoir les mêmes dimensions.")
        foreground_mask = np.where(mask > 127, 255, 0).astype(np.uint8)
        return cv2.bitwise_and(image, image, mask=foreground_mask), foreground_mask

    def blur_background(self, mask, ksize=9, sigma=22, *, median=False, grayscale=False, image=None):
        if image is None:
            image = self.image
        foreground, foreground_mask = self.remove_background_by_mask(mask, image)
        background_mask = cv2.bitwise_not(foreground_mask)
        background = cv2.bitwise_and(image, image, mask=background_mask)
        ksize = max(1, ksize)
        if median:
            background = self.median_blur(ksize + (ksize % 2 == 0), background)
        else:
            background = self.blur((ksize, ksize), background, sigma=sigma)
        if grayscale:
            background = cv2.cvtColor(background, cv2.COLOR_BGR2GRAY)
            background = cv2.cvtColor(background, cv2.COLOR_GRAY2BGR)
        return cv2.bitwise_or(foreground, background), background_mask

    def background_effects_by_ml(self, model_path, background_path):
        from pixellib.tune_bg import alter_bg

        change_bg = alter_bg()
        change_bg.load_pascalvoc_model(str(model_path))
        removed = change_bg.color_bg(self.image_name, colors=(0, 0, 0))
        gray = change_bg.gray_bg(self.image_name)
        blurred = change_bg.blur_bg(self.image_name, low=True)
        replaced = change_bg.change_bg_img(
            f_image_path=self.image_name, b_image_path=str(background_path)
        )
        return removed, gray, blurred, replaced

    def blend_with_mask(self, blend, mask, image=None):

        if image is None:
            image = self.image

        blend = cv2.resize(blend, image.shape[1::-1])
        # INTER_NEAREST garde un masque binaire (0/255) : pas de valeurs intermédiaires sur les bords
        mask = cv2.resize(mask, image.shape[1::-1], interpolation=cv2.INTER_NEAREST)
        # cv2.add sature à 255 au lieu de déborder comme le + sur uint8
        result = cv2.add(cv2.bitwise_and(blend, mask), cv2.bitwise_and(image, (255-mask)))

        return result

    def perspective_warp(self,points, width, height, image=None):

        if image is None:
            image = self.image
        
        pts_source = np.float32([points[0], points[1], points[3], points[2]])
        pts_dest = np.float32([[0,0], [width, 0], [0, height], [width, height]])

        matrix = cv2.getPerspectiveTransform(pts_source, pts_dest)
        warped = cv2.warpPerspective(image, matrix, (width, height))

        return warped

    def blur(self, ksize=(1,1), image=None, *, sigma=0):
        if image is None:
            image = self.image
            
        if ksize[0] % 2 == 0:
            ksize = (ksize[0]+1, ksize[1])
        if ksize[1] % 2 == 0:
            ksize = (ksize[0], ksize[1]+1)

        result_image = cv2.GaussianBlur(image, ksize, sigma)

        return result_image
    
    
    def median_blur(self, ksize=1, image=None):

        if image is None:
            image = self.image
        
        result_image = cv2.medianBlur(image, ksize)
        return result_image

