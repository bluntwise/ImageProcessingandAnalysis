import cv2
import common.ImageProcessing as ip

def empty(a):
    pass

if __name__ == "__main__":
    iproc = ip.ImageProcessing("Original", "../img/william.jpg")
    iproc.show(image=iproc.resize(65, iproc.image))

    h_min, h_max = 25, 81
    s_min, s_max = 0, 255
    v_min, v_max = 0, 162

    cv2.namedWindow("TrackBars")
    cv2.resizeWindow("TrackBars", 640, 240)
    cv2.createTrackbar("Hue Min", "TrackBars", h_min, 179, empty)
    cv2.createTrackbar("Hue Max", "TrackBars", h_max, 179, empty)
    cv2.createTrackbar("Sat Min", "TrackBars", s_min, 255, empty)
    cv2.createTrackbar("Sat Max", "TrackBars", s_max, 255, empty)
    cv2.createTrackbar("Val Min", "TrackBars", v_min, 255, empty)
    cv2.createTrackbar("Val Max", "TrackBars", v_max, 255, empty)

    while True:
        h_min = cv2.getTrackbarPos("Hue Min", "TrackBars")
        h_max = cv2.getTrackbarPos("Hue Max", "TrackBars")
        s_min = cv2.getTrackbarPos("Sat Min", "TrackBars")
        s_max = cv2.getTrackbarPos("Sat Max", "TrackBars")
        v_min = cv2.getTrackbarPos("Val Min", "TrackBars")
        v_max = cv2.getTrackbarPos("Val Max", "TrackBars")

        bg_removed, mask = iproc.remove_background_by_color((h_min, s_min, v_min), (h_max, s_max, v_max))
        iproc.show(image=iproc.resize(65, bg_removed), title="Background Removed")
        ch = cv2.waitKey(10)
        if (ch & 0xFF == ord('q')):
            break
    cv2.destroyAllWindows()