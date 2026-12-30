"""Draw square/rectangle frames with your fingertips and drop images into them.

Run:  python b.py              (webcam)
      python b.py video.mp4    (video file, result saved to output.mp4)

Put pictures in the "images" folder next to this file to see them in the tray.

Pinch thumb + index (or hold the left mouse button) and use the bottom taskbar:
  Frame    drag from one corner to the opposite one
  Pen      your fingertips leave a mark while pinched
  Picture  tap a picture in the tray, then tap a frame
  Erase    tap a frame to delete it, or rub over pen marks
  Clear    remove everything
A picture can also be dragged from the tray onto a frame with any tool.
Keys: u undo | c clear | s save snapshot | q quit
"""

import math
import sys
from functools import lru_cache
from pathlib import Path
import cv2
import mediapipe as mp
import numpy as np
from PIL import Image, ImageDraw, ImageFont

# Text and taskbar colors (BGR)
TEXT = (59, 41, 30)  # dark slate
ACCENT = (235, 99, 37)  # blue
PANEL = (252, 250, 248)  # off-white
BORDER = (225, 213, 203)
FONT_FILE = "seguisb.ttf"  # Segoe UI Semibold, included with Windows

WINDOW = "Fingertip Draw"
IMAGE_DIR = Path(__file__).with_name("images")
MAX_HANDS = 4
MAX_IMAGES = 6
COLOR = (0, 0, 0)  # black
THICKNESS = 2
TRAY_WIDTH = 160
TASKBAR = 56
TOOLS = ("Frame", "Pen", "Picture", "Erase", "Clear")
ERASER = 20  # radius for rubbing out pen marks

# Pinch distance relative to palm size; two values avoid flickering
PINCH_ON = 0.3
PINCH_OFF = 0.45

SQUARE_TOLERANCE = 0.15  # how unequal the sides may be and still snap
MIN_SIDE = 60  # ignore accidental pinches


def make_box(start, end):
    """Return the two corners, evening out the sides if they are nearly equal."""
    dx, dy = end[0] - start[0], end[1] - start[1]
    width, height = abs(dx), abs(dy)
    if abs(width - height) <= SQUARE_TOLERANCE * max(width, height):
        side = (width + height) // 2
        end = (
            start[0] + (side if dx >= 0 else -side),
            start[1] + (side if dy >= 0 else -side),
        )
    return start, end


def inside(point, rect):
    x1, y1, x2, y2 = rect
    return x1 <= point[0] < x2 and y1 <= point[1] < y2


def paste(frame, image, rect):
    """Fill rect with the image, cropping the excess and staying on screen."""
    x1, y1, x2, y2 = rect
    width, height = x2 - x1, y2 - y1
    if width <= 0 or height <= 0:
        return
    scale = max(width / image.shape[1], height / image.shape[0])
    size = (
        max(width, round(image.shape[1] * scale)),
        max(height, round(image.shape[0] * scale)),
    )
    resized = cv2.resize(image, size)
    left, top = (size[0] - width) // 2, (size[1] - height) // 2
    crop = resized[top : top + height, left : left + width]

    h, w = frame.shape[:2]
    cx1, cy1, cx2, cy2 = max(x1, 0), max(y1, 0), min(x2, w), min(y2, h)
    if cx1 < cx2 and cy1 < cy2:
        frame[cy1:cy2, cx1:cx2] = crop[cy1 - y1 : cy2 - y1, cx1 - x1 : cx2 - x1]


@lru_cache(maxsize=64)
def text_mask(text, size):
    """Render text once as an opacity mask; OpenCV only has plain stroke fonts."""
    try:
        font = ImageFont.truetype(FONT_FILE, size)
    except OSError:
        font = ImageFont.load_default(size)
    left, top, right, bottom = font.getbbox(text)
    # Fixed height keeps baselines level between words with and without descenders
    image = Image.new("L", (right - left, round(size * 1.4)))
    ImageDraw.Draw(image).text((-left, 0), text, font=font, fill=255)
    return np.asarray(image, np.float32)[..., None] / 255


def put_text(screen, text, center, color=TEXT, size=19):
    mask = text_mask(text, size)
    height, width = mask.shape[:2]
    x, y = center[0] - width // 2, center[1] - height // 2
    x1, y1 = max(x, 0), max(y, 0)
    x2, y2 = min(x + width, screen.shape[1]), min(y + height, screen.shape[0])
    if x1 < x2 and y1 < y2:
        alpha = mask[y1 - y : y2 - y, x1 - x : x2 - x]
        area = screen[y1:y2, x1:x2]
        area[:] = area * (1 - alpha) + np.array(color) * alpha


def rounded_box(screen, rect, color, radius=10):
    x1, y1, x2, y2 = rect
    cv2.rectangle(screen, (x1 + radius, y1), (x2 - radius, y2), color, -1)
    cv2.rectangle(screen, (x1, y1 + radius), (x2, y2 - radius), color, -1)
    for x in (x1 + radius, x2 - radius):
        for y in (y1 + radius, y2 - radius):
            cv2.circle(screen, (x, y), radius, color, -1, cv2.LINE_AA)


def load_images(folder=IMAGE_DIR):
    images = []
    for path in sorted(folder.glob("*")):
        if path.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp", ".webp"):
            # imread cannot open non-ASCII paths on Windows
            image = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
            if image is not None:
                images.append(image)
        if len(images) == MAX_IMAGES:
            break
    return images


class Frame:
    def __init__(self, box):
        (x1, y1), (x2, y2) = box
        self.rect = (min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2))
        self.image = None


class Board:
    """Taskbar, tray, frames and pen marks, shared by all hands and the mouse."""

    def __init__(self, images):
        self.images = images
        self.frames = []
        self.strokes = []  # lists of points
        self.history = []  # frames and strokes in creation order, for undo
        self.tool = "Frame"
        self.selected = 0  # tray picture used by the Picture tool
        self.size = (1280, 720)

    def taskbar_slots(self):
        width, height = self.size
        step = min(130, (width - TRAY_WIDTH) // len(TOOLS))
        return [
            (i * step + 5, height - TASKBAR + 8, (i + 1) * step - 5, height - 8)
            for i in range(len(TOOLS))
        ]

    def tray_slots(self):
        width, height = self.size
        step = min(110, (height - 20) // max(len(self.images), 1))
        left = width - TRAY_WIDTH + 15
        return [
            (left, 10 + i * step, width - 15, i * step + step)
            for i in range(len(self.images))
        ]

    def frame_at(self, point):
        for frame in reversed(self.frames):
            if inside(point, frame.rect):
                return frame
        return None

    def remove(self, item):
        if item in self.frames:
            self.frames.remove(item)
        elif item in self.strokes:
            self.strokes.remove(item)
        if item in self.history:
            self.history.remove(item)

    def undo(self):
        if self.history:
            self.remove(self.history[-1])

    def clear(self):
        self.frames.clear()
        self.strokes.clear()
        self.history.clear()

    def rub(self, point):
        """Erase pen marks under point; return True if there were any."""
        hit = False
        for points in list(self.strokes):
            # Sample along each segment so quickly drawn lines can be hit too
            if any(
                math.dist(point, (a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t))
                <= ERASER
                for a, b in zip(points, points[1:] or points)
                for t in np.linspace(0, 1, int(math.dist(a, b) // ERASER) + 2)
            ):
                self.remove(points)
                hit = True
        return hit

    def press(self, point):
        """Start an action; return what is being dragged, if anything."""
        if point[0] >= self.size[0] - TRAY_WIDTH:
            for i, slot in enumerate(self.tray_slots()):
                if inside(point, slot):
                    self.selected = i
                    return {"image": self.images[i], "at": point}
            return None

        if point[1] >= self.size[1] - TASKBAR:
            for tool, slot in zip(TOOLS, self.taskbar_slots()):
                if inside(point, slot):
                    if tool == "Clear":
                        self.clear()
                    else:
                        self.tool = tool
            return None

        frame = self.frame_at(point)
        if self.tool == "Erase":
            if not self.rub(point) and frame:
                self.remove(frame)
                return None
            return {"erase": True}
        if self.tool == "Picture":
            if frame and self.images:
                frame.image = self.images[self.selected]
            return None
        if self.tool == "Pen":
            stroke = [point]
            self.strokes.append(stroke)
            self.history.append(stroke)
            return {"stroke": stroke}
        return {"start": point, "box": (point, point)}

    def move(self, action, point):
        if not action:
            return
        if "image" in action:
            action["at"] = point
        elif "erase" in action:
            self.rub(point)
        elif "stroke" in action:
            # No ink on the tray or taskbar
            if (
                point[0] < self.size[0] - TRAY_WIDTH
                and point[1] < self.size[1] - TASKBAR
            ):
                action["stroke"].append(point)
        else:
            action["box"] = make_box(action["start"], point)

    def release(self, action):
        if not action:
            return
        if "image" in action:
            target = self.frame_at(action["at"])
            if target:
                target.image = action["image"]
        elif "box" in action:
            (x1, y1), (x2, y2) = action["box"]
            # Keep the frame clear of the tray, taskbar and screen edges
            right, bottom = self.size[0] - TRAY_WIDTH, self.size[1] - TASKBAR
            x1, x2 = (min(max(x, 0), right) for x in (x1, x2))
            y1, y2 = (min(max(y, 0), bottom) for y in (y1, y2))
            if min(abs(x2 - x1), abs(y2 - y1)) >= MIN_SIDE:
                frame = Frame(((x1, y1), (x2, y2)))
                self.frames.append(frame)
                self.history.append(frame)

    def draw_strokes(self, screen):
        for points in self.strokes:
            for a, b in zip(points, points[1:] or points):
                cv2.line(screen, a, b, COLOR, THICKNESS, cv2.LINE_AA)

    def draw_taskbar(self, screen):
        width, height = self.size
        screen[height - TASKBAR :, : width - TRAY_WIDTH] = PANEL
        for tool, slot in zip(TOOLS, self.taskbar_slots()):
            x1, y1, x2, y2 = slot
            active = tool == self.tool
            rounded_box(screen, slot, ACCENT if active else BORDER)
            if not active:
                rounded_box(screen, (x1 + 1, y1 + 1, x2 - 1, y2 - 1), PANEL, 9)
            center = ((x1 + x2) // 2, (y1 + y2) // 2)
            put_text(screen, tool, center, (255, 255, 255) if active else TEXT)

    def draw(self, screen, actions):
        width, height = self.size
        for frame in self.frames:
            if frame.image is not None:
                paste(screen, frame.image, frame.rect)
            cv2.rectangle(screen, frame.rect[:2], frame.rect[2:], COLOR, THICKNESS)
        self.draw_strokes(screen)
        self.draw_taskbar(screen)
        screen[:, width - TRAY_WIDTH :] = PANEL
        cv2.line(
            screen,
            (width - TRAY_WIDTH, 0),
            (width - TRAY_WIDTH, height),
            BORDER,
            THICKNESS,
        )
        for i, (image, slot) in enumerate(zip(self.images, self.tray_slots())):
            paste(screen, image, slot)
            selected = i == self.selected
            cv2.rectangle(
                screen,
                slot[:2],
                slot[2:],
                ACCENT if selected else BORDER,
                4 if selected else 1,
            )
        if not self.images:
            for row, text in enumerate(("Add pictures", "to the", "images folder")):
                center = (width - TRAY_WIDTH // 2, 40 + row * 28)
                put_text(screen, text, center, size=17)

        for action in actions:
            if action and "image" in action:
                x, y = action["at"]
                paste(screen, action["image"], (x - 60, y - 40, x + 60, y + 40))
            elif action and "box" in action:
                cv2.rectangle(screen, *action["box"], COLOR, THICKNESS)


class Pen:
    """Pinch state for one hand."""

    def __init__(self):
        self.pinching = False
        self.action = None
        self.wrist = None

    def update(self, wrist, thumb, index, palm_size, board):
        self.wrist = wrist
        ratio = math.dist(thumb, index) / max(palm_size, 1)
        point = ((thumb[0] + index[0]) // 2, (thumb[1] + index[1]) // 2)
        # In a fist the two tips also touch, but the index tip is near the wrist
        fist = math.dist(wrist, index) < 1.1 * palm_size
        pinching = not fist and ratio < (PINCH_OFF if self.pinching else PINCH_ON)

        if not pinching:
            self.release(board)
        elif not self.pinching:
            self.pinching = True
            self.action = board.press(point)
        else:
            board.move(self.action, point)
        return point

    def release(self, board):
        board.release(self.action)
        self.cancel()
        self.pinching = False

    def cancel(self):
        self.action = None


def match_pens(pens, hands, board):
    """Return one pen per hand (21 points each), following hands by wrist position."""
    pairs = sorted(
        (math.dist(pen.wrist, points[0]), i, j)
        for i, points in enumerate(hands)
        for j, pen in enumerate(pens)
        # A jump of more than two palm lengths is treated as a different hand
        if math.dist(pen.wrist, points[0]) < 2 * math.dist(points[0], points[9])
    )
    matched, used = {}, set()
    for _, i, j in pairs:
        if i not in matched and j not in used:
            matched[i] = pens[j]
            used.add(j)

    for j, pen in enumerate(pens):
        if j not in used:
            pen.release(board)

    return [matched.get(i) or Pen() for i in range(len(hands))]


def main():
    source = sys.argv[1] if len(sys.argv) > 1 else 0
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        sys.exit(f"Could not open video source: {source}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    if source == 0:
        # Ask for 16:9 HD; the camera falls back to its closest supported size
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    cv2.setWindowProperty(WINDOW, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

    board = Board(load_images())
    mouse = {"action": None}

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            mouse["action"] = board.press((x, y))
        elif event == cv2.EVENT_MOUSEMOVE:
            board.move(mouse["action"], (x, y))
        elif event == cv2.EVENT_LBUTTONUP:
            board.release(mouse["action"])
            mouse["action"] = None

    cv2.setMouseCallback(WINDOW, on_mouse)

    hands = mp.solutions.hands.Hands(
        static_image_mode=False,
        max_num_hands=MAX_HANDS,
        min_detection_confidence=0.6,
        min_tracking_confidence=0.6,
    )
    pens = []
    writer = None

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if source == 0:
            frame = cv2.flip(frame, 1)  # mirror the webcam only

        h, w, _ = frame.shape
        board.size = (w, h)
        results = hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        hands_points = [
            [(int(p.x * w), int(p.y * h)) for p in landmarks.landmark]
            for landmarks in results.multi_hand_landmarks or []
        ]
        pens = match_pens(pens, hands_points, board)

        cursors = []
        for pen, points in zip(pens, hands_points):
            palm_size = math.dist(points[0], points[9])
            cursor = pen.update(points[0], points[4], points[8], palm_size, board)
            cursors.append((cursor, points[4], points[8]))

        board.draw(frame, [pen.action for pen in pens] + [mouse["action"]])

        # Drawn last so the hand stays visible over images and the tray
        for cursor, thumb, index in cursors:
            for tip in (thumb, index):
                cv2.circle(frame, tip, 6, COLOR, 1, cv2.LINE_AA)
            if board.tool == "Pen":
                # A pen whose nib sits where the fingertips mark
                x, y = cursor
                nib = np.array([(x, y), (x + 5, y - 13), (x + 13, y - 5)], np.int32)
                cv2.fillPoly(frame, [nib], COLOR, cv2.LINE_AA)
                cv2.line(frame, (x + 9, y - 9), (x + 30, y - 30), COLOR, 6, cv2.LINE_AA)
            elif board.tool == "Erase":
                cv2.circle(frame, cursor, ERASER, COLOR, 1, cv2.LINE_AA)
            else:
                cv2.circle(frame, cursor, 3, COLOR, -1, cv2.LINE_AA)

        hint = "U  Undo      C  Clear      S  Save      Q  Quit"
        half = text_mask(hint, 17).shape[1] // 2 + 14
        rounded_box(frame, (10, 8, 10 + 2 * half, 42), PANEL)
        put_text(frame, hint, (10 + half, 25), size=17)

        if source != 0:
            if writer is None:
                writer = cv2.VideoWriter(
                    "output.mp4", cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h)
                )
            writer.write(frame)

        cv2.imshow(WINDOW, frame)
        key = chr(cv2.waitKey(1) & 0xFF)
        if key == "q":
            break
        elif key == "u":
            board.undo()
        elif key == "c":
            board.clear()
            mouse["action"] = None
            for pen in pens:
                pen.cancel()
        elif key == "s":
            cv2.imwrite("snapshot.png", frame)

    cap.release()
    if writer:
        writer.release()
    cv2.destroyAllWindows()
    hands.close()


if __name__ == "__main__":
    main()
