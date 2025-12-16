def resource_path(relative_path):
    try:
        base_path = sys._MEIPASS
    except Exception:
        base_path = os.path.abspath(".")
    return os.path.join(base_path, relative_path)


sound_chomp = sound_trap = sound_hit = None
try:
    pygame.mixer.init()
    if os.path.exists(resource_path("sound/chomp.mp3")):
        sound_chomp = pygame.mixer.Sound(resource_path("sound/chomp.mp3"))
    if os.path.exists(resource_path("sound/trap.mp3")):
        sound_trap = pygame.mixer.Sound(resource_path("sound/trap.mp3"))
    if os.path.exists(resource_path("sound/hit.mp3")):
        sound_hit = pygame.mixer.Sound(resource_path("sound/hit.mp3"))
except Exception:
    sound_chomp = sound_trap = sound_hit = None