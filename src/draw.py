"""Custom box and label style used in the output video (yellow box, black text)."""
import cv2

BOX_COLOR = (0, 255, 255)   # yellow (BGR)
TEXT_COLOR = (0, 0, 0)      # black
BOX_THICKNESS = 3
FONT = cv2.FONT_HERSHEY_SIMPLEX
FONT_SCALE = 0.7
FONT_THICKNESS = 2


def draw_plate(frame, x1, y1, x2, y2, label):
    cv2.rectangle(frame, (x1, y1), (x2, y2), BOX_COLOR, BOX_THICKNESS)
    (tw, th), baseline = cv2.getTextSize(label, FONT, FONT_SCALE, FONT_THICKNESS)
    top = max(y1 - th - baseline - 10, 0)
    cv2.rectangle(frame, (x1, top), (x1 + tw + 10, y1), BOX_COLOR, -1)
    cv2.putText(frame, label, (x1 + 5, y1 - 7), FONT, FONT_SCALE, TEXT_COLOR, FONT_THICKNESS)
