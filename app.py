import cv2
import mediapipe as mp
import pyautogui
import math
import time

# --------------------------------------------------
# SETTINGS
# --------------------------------------------------

pyautogui.PAUSE = 0.01
pyautogui.FAILSAFE = True

screen_width, screen_height = pyautogui.size()

CAMERA_MARGIN = 80
SMOOTHING = 5

# --------------------------------------------------
# MEDIAPIPE SETUP
# --------------------------------------------------

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

camera = cv2.VideoCapture(0)

# --------------------------------------------------
# VARIABLES
# --------------------------------------------------

previous_mouse_x = screen_width // 2
previous_mouse_y = screen_height // 2

left_click_ready = True
right_click_ready = True
volume_ready = True

last_scroll_time = 0

status = "Show your hand"

# --------------------------------------------------
# FUNCTIONS
# --------------------------------------------------

def distance(point1, point2):
    return math.sqrt(
        (point1.x - point2.x) ** 2 +
        (point1.y - point2.y) ** 2
    )


def finger_is_up(landmarks, tip, pip):
    return landmarks[tip].y < landmarks[pip].y


def get_fingers(landmarks):

    index = finger_is_up(landmarks, 8, 6)
    middle = finger_is_up(landmarks, 12, 10)
    ring = finger_is_up(landmarks, 16, 14)
    pinky = finger_is_up(landmarks, 20, 18)

    return index, middle, ring, pinky


def map_value(value, old_min, old_max, new_min, new_max):

    value = max(old_min, min(value, old_max))

    return (
        (value - old_min)
        * (new_max - new_min)
        / (old_max - old_min)
        + new_min
    )


# --------------------------------------------------
# MAIN LOOP
# --------------------------------------------------

while True:

    success, frame = camera.read()

    if not success:
        print("Camera frame not received")
        break

    frame = cv2.flip(frame, 1)

    frame_height, frame_width, _ = frame.shape

    rgb_frame = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2RGB
    )

    result = hands.process(rgb_frame)

    status = "Waiting for gesture"

    # Active mouse area
    cv2.rectangle(
        frame,
        (CAMERA_MARGIN, CAMERA_MARGIN),
        (
            frame_width - CAMERA_MARGIN,
            frame_height - CAMERA_MARGIN
        ),
        (255, 255, 255),
        2
    )

    if result.multi_hand_landmarks:

        for hand_landmarks in result.multi_hand_landmarks:

            landmarks = hand_landmarks.landmark

            mp_draw.draw_landmarks(
                frame,
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS
            )

            # ---------------------------------------
            # FINGER STATUS
            # ---------------------------------------

            index_up, middle_up, ring_up, pinky_up = get_fingers(
                landmarks
            )

            fingers_up = sum([
                index_up,
                middle_up,
                ring_up,
                pinky_up
            ])

            # ---------------------------------------
            # DISTANCES
            # ---------------------------------------

            thumb_index_distance = distance(
                landmarks[4],
                landmarks[8]
            )

            thumb_ring_distance = distance(
                landmarks[4],
                landmarks[16]
            )

            # ---------------------------------------
            # THUMB UP / DOWN
            # ---------------------------------------

            thumb_up = (
                landmarks[4].y < landmarks[3].y
                and fingers_up == 0
            )

            thumb_down = (
                landmarks[4].y > landmarks[3].y
                and fingers_up == 0
            )

            # =======================================
            # OPEN PALM = PAUSE
            # =======================================

            if (
                index_up
                and middle_up
                and ring_up
                and pinky_up
            ):

                status = "PAUSED"

                volume_ready = True

            # =======================================
            # THUMB UP = VOLUME UP
            # =======================================

            elif thumb_up:

                status = "Volume Up"

                if volume_ready:

                    pyautogui.press("volumeup")

                    volume_ready = False

                    time.sleep(0.12)

            # =======================================
            # THUMB DOWN = VOLUME DOWN
            # =======================================

            elif thumb_down:

                status = "Volume Down"

                if volume_ready:

                    pyautogui.press("volumedown")

                    volume_ready = False

                    time.sleep(0.12)

            # =======================================
            # SCROLL UP
            # INDEX + MIDDLE
            # =======================================

            elif (
                index_up
                and middle_up
                and not ring_up
                and not pinky_up
            ):

                status = "Scroll Up"

                current_time = time.time()

                if current_time - last_scroll_time > 0.08:

                    pyautogui.scroll(2)

                    last_scroll_time = current_time

            # =======================================
            # SCROLL DOWN
            # INDEX + MIDDLE + RING
            # =======================================

            elif (
                index_up
                and middle_up
                and ring_up
                and not pinky_up
            ):

                status = "Scroll Down"

                current_time = time.time()

                if current_time - last_scroll_time > 0.08:

                    pyautogui.scroll(-2)

                    last_scroll_time = current_time

            else:

                volume_ready = True

                # ===================================
                # LEFT CLICK
                # THUMB + INDEX
                # ===================================

                if thumb_index_distance < 0.045:

                    status = "Left Click"

                    if left_click_ready:

                        pyautogui.click()

                        left_click_ready = False

                elif thumb_index_distance > 0.065:

                    left_click_ready = True

                # ===================================
                # RIGHT CLICK
                # THUMB + RING
                # ===================================

                if (
                    thumb_ring_distance < 0.045
                    and thumb_index_distance > 0.055
                ):

                    status = "Right Click"

                    if right_click_ready:

                        pyautogui.rightClick()

                        right_click_ready = False

                elif thumb_ring_distance > 0.065:

                    right_click_ready = True

                # ===================================
                # MOUSE MOVEMENT
                # INDEX FINGER ONLY
                # ===================================

                if (
                    index_up
                    and not middle_up
                    and not ring_up
                    and not pinky_up
                    and thumb_index_distance > 0.055
                ):

                    status = "Mouse Movement"

                    index_tip = landmarks[8]

                    finger_x = int(
                        index_tip.x * frame_width
                    )

                    finger_y = int(
                        index_tip.y * frame_height
                    )

                    # Green circle on index finger
                    cv2.circle(
                        frame,
                        (finger_x, finger_y),
                        12,
                        (0, 255, 0),
                        -1
                    )

                    # Camera → screen coordinates
                    target_x = map_value(
                        finger_x,
                        CAMERA_MARGIN,
                        frame_width - CAMERA_MARGIN,
                        10,
                        screen_width - 10
                    )

                    target_y = map_value(
                        finger_y,
                        CAMERA_MARGIN,
                        frame_height - CAMERA_MARGIN,
                        10,
                        screen_height - 10
                    )

                    # Smooth movement
                    current_mouse_x = (
                        previous_mouse_x
                        +
                        (
                            target_x
                            - previous_mouse_x
                        ) / SMOOTHING
                    )

                    current_mouse_y = (
                        previous_mouse_y
                        +
                        (
                            target_y
                            - previous_mouse_y
                        ) / SMOOTHING
                    )

                    pyautogui.moveTo(
                        current_mouse_x,
                        current_mouse_y
                    )

                    previous_mouse_x = current_mouse_x
                    previous_mouse_y = current_mouse_y

    # --------------------------------------------------
    # TOP STATUS BAR
    # --------------------------------------------------

    cv2.rectangle(
        frame,
        (0, 0),
        (frame_width, 60),
        (0, 0, 0),
        -1
    )

    cv2.putText(
        frame,
        status,
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (0, 255, 0),
        2
    )

    cv2.putText(
        frame,
        "Q = Exit",
        (frame_width - 120, 38),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (255, 255, 255),
        1
    )

    cv2.imshow(
        "AI Hand Gesture Controller",
        frame
    )

    # Press Q to exit
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break


# --------------------------------------------------
# CLOSE EVERYTHING
# --------------------------------------------------

camera.release()
hands.close()
cv2.destroyAllWindows()