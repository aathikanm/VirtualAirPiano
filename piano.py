import cv2
import mediapipe as mp
import pygame

pygame.mixer.init()

sounds = {
    'C': pygame.mixer.Sound("C.wav"),
    'D': pygame.mixer.Sound("D.wav"),
    'E': pygame.mixer.Sound("E.wav"),
    'F': pygame.mixer.Sound("F.wav"),
    'G': pygame.mixer.Sound("G.wav"),
    'A': pygame.mixer.Sound("A.wav"),
    'B': pygame.mixer.Sound("B.wav")
}

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=1)
mp_draw = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)

last_zone = None  # To store last played zone

while True:
    success, img = cap.read()
    img = cv2.flip(img, 1)
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    result = hands.process(img_rgb)

    height, width, _ = img.shape
    zone_width = width // 7
    zones = [zone_width * i for i in range(1, 7)]

    for x in zones:
        cv2.line(img, (x, 0), (x, height), (255, 0, 0), 2)

    if result.multi_hand_landmarks:
        for handLms in result.multi_hand_landmarks:
            for id, lm in enumerate(handLms.landmark):
                if id == 8:
                    cx, cy = int(lm.x * width), int(lm.y * height)
                    cv2.circle(img, (cx, cy), 15, (0, 255, 0), cv2.FILLED)

                    # Determine zone number (0 to 6)
                    zone = cx // zone_width

                    if zone != last_zone:  # Only play if zone changed
                        if zone == 0:
                            sounds['C'].play()
                        elif zone == 1:
                            sounds['D'].play()
                        elif zone == 2:
                            sounds['E'].play()
                        elif zone == 3:
                            sounds['F'].play()
                        elif zone == 4:
                            sounds['G'].play()
                        elif zone == 5:
                            sounds['A'].play()
                        elif zone == 6:
                            sounds['B'].play()

                        last_zone = zone  # Update last zone

            mp_draw.draw_landmarks(img, handLms, mp_hands.HAND_CONNECTIONS)

    cv2.imshow("Virtual Air Piano", img)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
