import cv2, mediapipe as mp, pygame, random, math, time, numpy as np, os, sys

# ---------------- CONFIG ----------------
WIN_W, WIN_H = 800, 600
BASE_STEP = 8
INITIAL_LEN = 7
FOOD_RADIUS_NORMAL = 12
FOOD_RADIUS_BIG = 18
HEAD_RADIUS = 12
SMOOTHING = 0.18
CAM_W, CAM_H = 320, 240

TRAP_PROB = 0.30            # 30% trap
BIG_PROB = 0.10             # 10% big food
TRAP_EFFECT_TIME = 2.0
TRAP_LIFETIME = 5.0

SPEED_BOOST_INTERVAL = 5.0  # every 5 seconds
SPEED_BOOST_AMOUNT = 1    # small periodic boost

# thresholds to switch maps / skins
MAP2_THRESHOLD = 2
MAP3_THRESHOLD = 4

# screen shake
SHAKE_DURATION = 0.20
SHAKE_MAG = 8

# head flash when eating
HEAD_FLASH_TIME = 0.3
HEAD_FLASH_SCALE = 1.20  # 10% bigger

# teleport fade
TELEPORT_FADE_TIME = 0.18  # fade out + fade in total ~0.18 each

FPS = 30
# ----------------------------------------

# ---------------- mediapipe ----------------
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=1,
                       min_detection_confidence=0.55,
                       min_tracking_confidence=0.5)

# ---------------- pygame init ----------------
pygame.init()
screen = pygame.display.set_mode((WIN_W, WIN_H))
pygame.display.set_caption("Snake Game")
clock = pygame.time.Clock()
font = pygame.font.SysFont(None, 28)
font_big = pygame.font.SysFont(None, 40)

# ---------------- camera (OpenCV) ----------------
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAM_W)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_H)

# ---------------- sounds (optional) ----------------
sound_chomp = sound_trap = sound_hit = None
try:
    pygame.mixer.init()
    if os.path.exists("minigame/sound/chomp.mp3"):
        sound_chomp = pygame.mixer.Sound("minigame/sound/chomp.mp3")
    if os.path.exists("minigame/sound/trap.mp3"):
        sound_trap = pygame.mixer.Sound("minigame/sound/trap.mp3")
    if os.path.exists("minigame/sound/hit.mp3"):
        sound_hit = pygame.mixer.Sound("minigame/sound/hit.mp3")
except Exception:
    sound_chomp = sound_trap = sound_hit = None
# ---------------- helpers ----------------
def dist(a, b):
    return math.hypot(a[0]-b[0], a[1]-b[1])

def random_pos(margin=50):
    return (random.randint(margin, WIN_W-margin), random.randint(margin, WIN_H-margin))

def point_segment_distance(px, py, ax, ay, bx, by):
    A = np.array([ax, ay], dtype=float)
    B = np.array([bx, by], dtype=float)
    P = np.array([px, py], dtype=float)
    AB = B - A
    if np.allclose(AB, 0):
        return np.linalg.norm(P - A)
    t = np.dot(P - A, AB) / np.dot(AB, AB)
    t = max(0.0, min(1.0, t))
    closest = A + t * AB
    return np.linalg.norm(P - closest)

# ---------------- maps (segments) ----------------
def generate_map(map_id):
    if map_id == 1:
        return [
            (140, 120, 260, 120),
            (360, 220, 380, 340),
            (520, 420, 640, 420),
            (220, 500, 240, 420),
            (480, 80, 520, 120),
            (60, 320, 90, 420),
            (700, 40, 720, 160),
        ]
    elif map_id == 2:
        return [
            (120, 160, 260, 160),
            (300, 280, 320, 400),
            (380, 120, 520, 120),
            (450, 320, 470, 440),
            (200, 360, 340, 360),
            (560, 220, 640, 260),
            (100, 480, 180, 480),
        ]
    else:
        return [
            (100, 120, 220, 120),
            (220, 200, 240, 320),
            (300, 260, 460, 260),
            (520, 100, 540, 260),
            (600, 200, 720, 200),
            (360, 420, 520, 420),
            (480, 340, 500, 480),
        ]

# ---------------- skin system (simple) ----------------
# skin_idx: 0=Forest (green),1=Thunder (blue),2=Inferno (red)
def skin_color(idx, length, skin_idx):
    if skin_idx == 0:  # Forest
        g = 200 - min(150, idx * 4)
        r = 40
        b = 40 + min(120, idx * 2)
        return (r, g, b)
    elif skin_idx == 1:  # Thunder / blue
        r = max(40, 150 - idx*2)
        g = 180 - min(120, idx*3)
        b = 200 + min(55, idx*2)
        return (r, g, b)
    else:  # Inferno
        r = 240
        g = max(30, 160 - idx * 6)
        b = max(0, 20 - idx * 2)
        return (r, g, b)

def draw_head(surface, pos, skin_idx, flash_scale=1.0, fire=False):
    x, y = int(pos[0]), int(pos[1])
    hr = int(HEAD_RADIUS * flash_scale)
    if skin_idx == 0:
        # forest: rim dark, inner green
        pygame.draw.circle(surface, (30, 80, 30), (x, y), hr+3)
        pygame.draw.circle(surface, (70, 180, 70), (x, y), hr)
    elif skin_idx == 1:
        # thunder: square-ish + glow
        rect = pygame.Rect(x-hr, y-hr, hr*2, hr*2)
        pygame.draw.rect(surface, (160,190,240), rect, border_radius=6)
        pygame.draw.rect(surface, (220,220,255), rect, 2, border_radius=6)
    else:
        # inferno: layered glow
        pygame.draw.circle(surface, (255,180,60), (x, y), hr+5)
        pygame.draw.circle(surface, (240,100,20), (x, y), hr+1)
        pygame.draw.circle(surface, (220,30,20), (x, y), hr)
    # eyes
    pygame.draw.circle(surface, (10,10,10), (x-4, y-3), 2)
    pygame.draw.circle(surface, (10,10,10), (x+4, y-3), 2)
    # fire overlay if speed effect
    if fire:
        s = pygame.Surface((hr*4, hr*4), pygame.SRCALPHA)
        pygame.draw.circle(s, (180, 40, 200, 70), (hr*2, hr*2), hr*2)
        surface.blit(s, (x-hr*2, y-hr*2), special_flags=pygame.BLEND_RGBA_ADD)

# ---------------- game map ----------------
current_map = 1
WALLS = generate_map(current_map)

snake = [(WIN_W//2 - i*(HEAD_RADIUS*2), WIN_H//2) for i in range(INITIAL_LEN)]
head_pos = np.array(snake[0], dtype=float)
target_pos = head_pos.copy()
smooth = head_pos.copy()

score = 0
state = "PLAY"   # PLAY | DYING | GAMEOVER
death_start = 0
DEATH_DURATION = 0.4

# spawn food: choose big/trap/normal
def spawn_food(trap_allowed=True):
    # Decide big first, then trap if not big
    margin = 50
    is_big = (random.random() < BIG_PROB)
    is_trap = False
    if not is_big and trap_allowed and (random.random() < TRAP_PROB):
        is_trap = True
    pos = random_pos(margin)
    return {
        'pos': pos,
        'is_trap': is_trap,
        'is_big': is_big,
        'spawn_time': time.time() if is_trap else 0.0
    }

food = spawn_food(trap_allowed=True)

# speed/trap state
speed_multiplier = 1.0
trap_speed_ends = 0.0

# periodic small speed boost
last_speed_boost = time.time()

# effects state
shake_until = 0.0
head_flash_until = 0.0
head_flash_scale = 1.0
teleport_fading = False
teleport_phase = None  # 'out' or 'in' or None
teleport_start = 0.0
teleport_target = (0,0)
teleport_mid_time = 0.0

# ---------------- collision helpers ----------------
def update_map_by_score():
    global current_map, WALLS
    if score >= MAP3_THRESHOLD:
        current_map = 3
    elif score >= MAP2_THRESHOLD:
        current_map = 2
    else:
        current_map = 1
    WALLS = generate_map(current_map)

def collide_walls(px, py):
    for (x1,y1,x2,y2) in WALLS:
        if point_segment_distance(px,py,x1,y1,x2,y2) < HEAD_RADIUS:
            return True
    return False

# ---------------- main loop ----------------
running = True
while running:
    # camera read (OpenCV window separate)
    ret, frame = cap.read()
    if ret:
        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = hands.process(rgb)
        cv2.imshow("Camera (press any key in terminal to close)", frame)
        cv2.waitKey(1)
        if res.multi_hand_landmarks:
            lm = res.multi_hand_landmarks[0].landmark[8]
            fx = int(lm.x * WIN_W)
            fy = int(lm.y * WIN_H)
            target_pos = np.array([fx, fy], dtype=float)

    # teleport fade handling - if mid fade, we skip normal movement visual until fade-in complete
    if teleport_fading:
        now = time.time()
        elapsed = now - teleport_start
        half = TELEPORT_FADE_TIME
        if teleport_phase == 'out':
            # progress out
            if elapsed >= half:
                # do teleport
                head_pos[:] = teleport_target
                # reposition snake head coordinate and smooth
                snake[0] = (int(head_pos[0]), int(head_pos[1]))
                smooth[:] = head_pos.copy()
                teleport_phase = 'in'
                teleport_start = time.time()
        elif teleport_phase == 'in':
            if elapsed >= half:
                teleport_fading = False
                teleport_phase = None

    # smoothing follow (only when not teleport fading out/in? still update target)
    smooth = smooth * (1-SMOOTHING) + target_pos * SMOOTHING

    # movement if not teleport out (we still move normally)
    vec = smooth - head_pos
    d = np.linalg.norm(vec)
    if d > 1 and not (teleport_fading and teleport_phase == 'out'):
        step = (vec / d) * min(BASE_STEP * speed_multiplier, d)
        head_pos += step

    # update snake body
    snake.insert(0, (int(head_pos[0]), int(head_pos[1])))
    snake.pop()  # do not die on tail collision per spec

    # eating check
    fx, fy = food['pos']
    current_food_radius = FOOD_RADIUS_BIG if food['is_big'] else FOOD_RADIUS_NORMAL
    if dist(snake[0], (fx, fy)) < HEAD_RADIUS + current_food_radius:
        # play sounds
        if food['is_trap']:
            if sound_trap:
                try: sound_trap.play()
                except: pass
        else:
            if sound_chomp:
                try: sound_chomp.play()
                except: pass

        # set head flash effect
        head_flash_until = time.time() + HEAD_FLASH_TIME
        head_flash_scale = HEAD_FLASH_SCALE if not food['is_trap'] else HEAD_FLASH_SCALE*1.08

        if food['is_trap']:
            # random trap effect
            effect = random.choice(['speed', 'teleport', 'shrink'])
            if effect == 'speed':
                speed_multiplier = 2.0
                trap_speed_ends = time.time() + TRAP_EFFECT_TIME
            elif effect == 'teleport':
                # start teleport fade
                teleport_fading = True
                teleport_phase = 'out'
                teleport_start = time.time()
                # choose target safe position
                tx, ty = random_pos(60)
                teleport_target = (tx, ty)
                teleport_mid_time = teleport_start + TELEPORT_FADE_TIME
            elif effect == 'shrink':
                if len(snake) > 6:
                    new_len = max(3, len(snake)//2)
                    snake = snake[:new_len]
            # screen shake
            shake_until = time.time() + SHAKE_DURATION

        else:
            # normal or big food
            if food['is_big']:
                score += 3
                # grow 3 segments
                for _ in range(3):
                    snake.append(snake[-1])
            else:
                score += 1
                snake.append(snake[-1])

        # spawn next food
        food = spawn_food(trap_allowed=True)
        update_map_by_score()

    # trap speed timeout
    if speed_multiplier > 1.0 and time.time() > trap_speed_ends:
        speed_multiplier = 1.0

    # trap lifetime: auto disappear if old
    if food['is_trap'] and (time.time() - food['spawn_time'] > TRAP_LIFETIME):
        food = spawn_food(trap_allowed=True)

    # periodic tiny speed boost
    if time.time() - last_speed_boost > SPEED_BOOST_INTERVAL:
        speed_multiplier += SPEED_BOOST_AMOUNT
        last_speed_boost = time.time()

    # collisions - walls
    if state == "PLAY" and collide_walls(head_pos[0], head_pos[1]):
        if sound_hit:
            try: sound_hit.play()
            except: pass
        state = "DYING"
        death_start = time.time()


    # collisions - bounds
    if state == "PLAY" and (
        head_pos[0] < -HEAD_RADIUS or
        head_pos[0] > WIN_W + HEAD_RADIUS or
        head_pos[1] < -HEAD_RADIUS or
        head_pos[1] > WIN_H + HEAD_RADIUS
    ):
        if sound_hit:
            try:
                sound_hit.play()
            except:
                pass
        state = "DYING"
        death_start = time.time()

    # ======================
    # DYING EFFECT 
    # ======================
    if state == "DYING":
        screen.fill((18, 18, 24))

        t = (time.time() - death_start) / DEATH_DURATION
        t = min(1.0, t)

        for i, p in enumerate(snake):
            alpha = int(255 * (1 - t))
            radius = max(2, int(HEAD_RADIUS * (1 - t)))

            s = pygame.Surface((radius * 2, radius * 2), pygame.SRCALPHA)
            pygame.draw.circle(
                s,
                (200, 200, 200, alpha),
                (radius, radius),
                radius
            )
            screen.blit(s, (p[0] - radius, p[1] - radius))

        pygame.display.flip()
        clock.tick(FPS)

        if t >= 1.0:
            state = "GAMEOVER"

        continue
    # ======================

    # ======================
    # GAME OVER STATE
    # ======================
    if state == "GAMEOVER":
        screen.fill((18, 18, 24))

        txt1 = font_big.render("GAME OVER", True, (255, 80, 80))
        txt2 = font.render("Press R to Restart | ESC to Quit", True, (200, 200, 200))

        screen.blit(txt1, (WIN_W//2 - txt1.get_width()//2, WIN_H//2 - 40))
        screen.blit(txt2, (WIN_W//2 - txt2.get_width()//2, WIN_H//2 + 10))

        pygame.display.flip()

        keys = pygame.key.get_pressed()
        if keys[pygame.K_r]:
            # reset game
            state = "PLAY"
            current_map = 1
            WALLS = generate_map(current_map)
            snake = [(WIN_W//2 - i*(HEAD_RADIUS*2), WIN_H//2) for i in range(INITIAL_LEN)]
            head_pos = np.array(snake[0], dtype=float)
            target_pos = head_pos.copy()
            smooth = head_pos.copy()
            score = 0
            food = spawn_food(True)
            speed_multiplier = 1.0
            last_speed_boost = time.time()
            shake_until = 0
            teleport_fading = False

        if keys[pygame.K_ESCAPE]:
            running = False

        clock.tick(FPS)
        continue   # ⛔ rất quan trọng
   
    # DRAW
    # handle screen shake offset
    offset_x = offset_y = 0
    if time.time() < shake_until:
        offset_x = random.randint(-SHAKE_MAG, SHAKE_MAG)
        offset_y = random.randint(-SHAKE_MAG, SHAKE_MAG)

    screen.fill((18, 18, 24))

    # draw walls
    for (x1,y1,x2,y2) in WALLS:
        pygame.draw.line(screen, (140,140,140), (x1+offset_x, y1+offset_y), (x2+offset_x, y2+offset_y), 10)

    # draw food
    fx, fy = food['pos']
    color = (180,40,40) if not food['is_trap'] else (150,40,180)
    radius = FOOD_RADIUS_BIG if food['is_big'] else FOOD_RADIUS_NORMAL
    pygame.draw.circle(screen, color, (int(fx)+offset_x, int(fy)+offset_y), radius)
    # ======================
    # draw snake body
    # determine skin index by current map
    skin_idx = 0 if current_map == 1 else (1 if current_map == 2 else 2)
    # draw body circles
    for i, p in enumerate(snake):
        col = skin_color(i, len(snake), skin_idx)
        r = int(HEAD_RADIUS * max(0.35, (1 - i/len(snake))*1.0))
        pygame.draw.circle(screen, col, (p[0]+offset_x, p[1]+offset_y), max(3, r))

    # head flash scale
    now = time.time()
    flash_scale = 1.0
    if now < head_flash_until:
        flash_scale = head_flash_scale
    # head fire overlay if currently in trap speed effect
    fire_overlay = (speed_multiplier > 1.0)
    draw_head(screen, (head_pos[0]+offset_x, head_pos[1]+offset_y), skin_idx, flash_scale, fire_overlay)

    # teleport fade overlay
    if teleport_fading:
        tnow = time.time()
        # if phase out
        if teleport_phase == 'out':
            progress = min(1.0, (tnow - teleport_start)/TELEPORT_FADE_TIME)
            alpha = int(progress * 255)
            s = pygame.Surface((WIN_W, WIN_H))
            s.set_alpha(alpha)
            s.fill((0,0,0))
            screen.blit(s, (0,0))
        elif teleport_phase == 'in':
            progress = min(1.0, (tnow - teleport_start)/TELEPORT_FADE_TIME)
            alpha = int((1.0 - progress) * 255)
            s = pygame.Surface((WIN_W, WIN_H))
            s.set_alpha(alpha)
            s.fill((0,0,0))
            screen.blit(s, (0,0))

    # HUD
    txt = font.render(f"Score: {score}  Map: {current_map}", True, (220,220,220))
    screen.blit(txt, (10, 8))
    # small hint
    hint = font.render("Restart: R   Quit: ESC", True, (180,180,180))
    screen.blit(hint, (10, 34))

    pygame.display.flip()
    clock.tick(FPS)

# cleanup
cap.release()
hands.close()
cv2.destroyAllWindows()
pygame.quit()
sys.exit()
