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

    def remove_bg_by_color(self, hsv_lower, hsv_upper, image=None):

        if image is None:
            image = self.image

        
        imgHSV = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(imgHSV, hsv_lower, hsv_upper)
        mask = 255 - mask

        mask = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
        bg_removed = cv2.bitwise_and(image, mask)

        return bg_removed, mask
    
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

    def blur(self, ksize=(1,1), image=None):
        if image is None:
            image = self.image
            
        if ksize[0] % 2 == 0:
            ksize = (ksize[0]+1, ksize[1])
        if ksize[1] % 2 == 0:
            ksize = (ksize[0], ksize[1]+1)

        result_image = cv2.GaussianBlur(image, ksize, 0)

        return result_image
    
    
    def median_blur(self, ksize=1, image=None):

        if image is None:
            image = self.image
        
        result_image = cv2.medianBlur(image, ksize)
        return result_image

