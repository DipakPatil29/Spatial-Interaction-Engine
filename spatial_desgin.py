import cv2
import mediapipe as mp
import numpy as np
import math
import time

# ---------------- CONFIGURATION ----------------
PROC_W, PROC_H = 640, 480 
DISP_W, DISP_H = 1280, 960

FOV = 500
FLOOR_Y = 300
FRICTION = 0.98 # Higher friction for space drift
# GRAVITY removed

PALETTE = [
    (0, 255, 255),   # Cyan
    (255, 0, 255),   # Magenta
    (0, 255, 0),     # Neon Green
    (255, 100, 0),   # Neon Orange
    (50, 100, 255)   # Blue
]

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    max_num_hands=2,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5,
    model_complexity=0
)

# ---------------- GEOMETRY & PHYSICS ----------------

class Entity:
    def __init__(self, x, y, z, size):
        self.x, self.y, self.z = x, y, z
        self.size = size
        self.color = PALETTE[int(time.time() * 10) % len(PALETTE)]
        self.vx, self.vy, self.vz = 0, 0, 0
        self.rx, self.ry, self.rz = 0, 0, 0
        self.held = False
        self.spawn_time = time.time()
        
    def update_physics(self):
        if self.held:
            self.vx, self.vy, self.vz = 0, 0, 0
            return

        # ZERO GRAVITY - Floating Breath
        # Small sine wave hover
        hover = math.sin(time.time() + self.spawn_time) * 0.2
        self.y += hover
        
        # Drift Physics with Friction
        self.x += self.vx
        self.y += self.vy
        self.z += self.vz
        
        self.vx *= FRICTION
        self.vy *= FRICTION
        self.vz *= FRICTION
        
        # Floor Bounce (Optional, maybe walls too?)
        if self.y + self.size/2 > FLOOR_Y + 100: # Virtual floor lower now
            self.y = FLOOR_Y + 100 - self.size/2
            self.vy = -self.vy * 0.5

    def get_faces(self): return []

class Cube(Entity):
    def get_faces(self):
        r = self.size / 2
        rot_mat = self._get_rot_matrix()
        v = [(-r, -r, -r), (r, -r, -r), (r, r, -r), (-r, r, -r),
             (-r, -r, r), (r, -r, r), (r, r, r), (-r, r, r)]
        v = self._transform(v, rot_mat)
        faces = [(v[0], v[1], v[2], v[3]), (v[1], v[5], v[6], v[2]),
                 (v[5], v[4], v[7], v[6]), (v[4], v[0], v[3], v[7]),
                 (v[4], v[5], v[1], v[0]), (v[3], v[2], v[6], v[7])]
        out = []
        for face_pts in faces:
            avg_z = sum([p[2] for p in face_pts]) / 4.0
            V1 = np.array(face_pts[0]) - np.array(face_pts[1])
            V2 = np.array(face_pts[2]) - np.array(face_pts[1]) 
            norm = np.cross(V1, V2)
            norm = norm / (np.linalg.norm(norm) + 1e-5)
            out.append( (avg_z, face_pts, norm) )
        return out

    def _get_rot_matrix(self):
        cx, sx = math.cos(self.rx), math.sin(self.rx)
        cy, sy = math.cos(self.ry), math.sin(self.ry)
        cz, sz = math.cos(self.rz), math.sin(self.rz)
        return (cx, sx, cy, sy, cz, sz)

    def _transform(self, verts, rot):
        cx, sx, cy, sy, cz, sz = rot
        out = []
        for vx, vy, vz in verts:
            y1 = vy * cx - vz * sx; z1 = vy * sx + vz * cx; x1 = vx
            x2 = x1 * cy + z1 * sy; z2 = -x1 * sy + z1 * cy; y2 = y1
            x3 = x2 * cz - y2 * sz; y3 = x2 * sz + y2 * cz; z3 = z2
            out.append((x3 + self.x, y3 + self.y, z3 + self.z))
        return out

class Wall(Cube):
    def get_faces(self):
        w, h, d = self.size, self.size, 20
        rot_mat = self._get_rot_matrix()
        v = [(-w/2, -h/2, -d/2), (w/2, -h/2, -d/2), (w/2, h/2, -d/2), (-w/2, h/2, -d/2),
             (-w/2, -h/2, d/2), (w/2, -h/2, d/2), (w/2, h/2, d/2), (-w/2, h/2, d/2)]
        v = self._transform(v, rot_mat)
        faces = [(v[0], v[1], v[2], v[3]), (v[1], v[5], v[6], v[2]),
                 (v[5], v[4], v[7], v[6]), (v[4], v[0], v[3], v[7]),
                 (v[4], v[5], v[1], v[0]), (v[3], v[2], v[6], v[7])]
        out = []
        for face_pts in faces:
            avg_z = sum([p[2] for p in face_pts]) / 4.0
            V1 = np.array(face_pts[0]) - np.array(face_pts[1])
            V2 = np.array(face_pts[2]) - np.array(face_pts[1]) 
            norm = np.cross(V1, V2)
            norm = norm / (np.linalg.norm(norm) + 1e-5)
            out.append( (avg_z, face_pts, norm) )
        return out

class Sphere(Entity):
    def get_faces(self):
        return [(self.z, [], None)]

# ---------------- ENGINE ----------------

class Engine:
    def __init__(self):
        self.camera_pos = [0, -200, -900]
        self.objects = []
        self.selected_object = None
        self.cam_rot_x = 0
        self.shapes = ["CUBE", "SPHERE", "WALL"]
        self.current_shape_idx = 0
        self.last_switch = 0
        self.light_vec = np.array([0.5, -1.0, 0.5]) 
        self.light_vec = self.light_vec / np.linalg.norm(self.light_vec)
        
    def project(self, points, w, h):
        out = []
        for x, y, z in points:
            x -= self.camera_pos[0]; y -= self.camera_pos[1]; z -= self.camera_pos[2]
            theta = self.cam_rot_x
            x_rot = x * math.cos(theta) - z * math.sin(theta)
            z_rot = x * math.sin(theta) + z * math.cos(theta)
            if z_rot <= 1: z_rot = 1
            factor = FOV / z_rot
            out.append((int(x_rot * factor + w/2), int(y * factor + h/2)))
        return out

    def snap(self):
        if not self.selected_object: return
        t = 80
        for obj in self.objects:
            if obj == self.selected_object: continue
            if abs(self.selected_object.x - obj.x) < t: self.selected_object.x = obj.x
            if abs(self.selected_object.z - obj.z) < t: self.selected_object.z = obj.z

    def update(self):
        for obj in self.objects:
            obj.update_physics()
            
    def render_cyber_hand(self, img, hand_landmarks, mode):
        h, w, _ = img.shape
        lm = hand_landmarks.landmark
        
        # Color Coding for Gestures
        col = (0, 255, 0) # Default
        if mode == "PINCH_INDEX": col = (0, 255, 255) # Cyan (Move)
        if mode == "PINCH_MIDDLE": col = (0, 255, 255) # Yellow (Scale) - OpenCV uses BGR: Cyan is (255,255,0), Yellow is (0,255,255)? No. BGR. Yellow is (0,255,255).
        if mode == "PINCH_MIDDLE": col = (0, 240, 255) # Gold/Yellowish
        if mode == "PINCH_RING": col = (255, 0, 255) # Magenta (Rotate)
        if mode == "FIST": col = (0, 0, 255) # Red (Spawn)

        points = []
        for i in range(21):
            px, py = int(lm[i].x * w), int(lm[i].y * h)
            points.append((px, py))
            
        connections = [
            (0,1),(1,2),(2,3),(3,4),(0,5),(5,6),(6,7),(7,8),
            (0,9),(9,10),(10,11),(11,12),(0,13),(13,14),(14,15),(15,16),
            (0,17),(17,18),(18,19),(19,20),(5,9),(9,13),(13,17)
        ]
        
        for i, j in connections:
            cv2.line(img, points[i], points[j], col, 1, cv2.LINE_AA)
            
        for px, py in points:
            cv2.circle(img, (px, py), 2, (255, 255, 255), -1, cv2.LINE_AA)

    def render(self, img, cursor_3d, mode="NONE"):
        h, w, _ = img.shape
        overlay = img.copy()
        
        # Grid
        floor_color = (60, 60, 60)
        for x in range(-2000, 2001, 400):
            p = self.project([(x, FLOOR_Y, -2000), (x, FLOOR_Y, 3000)], w, h)
            cv2.line(overlay, p[0], p[1], floor_color, 1)
        
        # Objects
        render_list = []
        for obj in self.objects:
            color = obj.color
            if obj == self.selected_object:
                # Pulse selection color
                color = (255, 255, 255)
            
            if isinstance(obj, Sphere):
                 render_list.append( (obj.z, 'SPHERE', obj, color) )
            else:
                 faces = obj.get_faces()
                 for f_z, f_pts, f_norm in faces:
                     render_list.append( (f_z, 'FACE', (f_pts, f_norm), color) )
                     
        render_list.sort(key=lambda x: -x[0])
        
        for item in render_list:
            z, type_, data, color = item
            if type_ == 'FACE':
                pts_3d, norm = data
                poly_2d = self.project(pts_3d, w, h)
                poly_np = np.array(poly_2d, np.int32)
                
                intensity = np.dot(norm, self.light_vec)
                intensity = np.clip((intensity + 1) / 2, 0.4, 1.0)
                fill_col = (int(color[0]*intensity), int(color[1]*intensity), int(color[2]*intensity))
                
                cv2.fillPoly(overlay, [poly_np], fill_col)
                cv2.polylines(overlay, [poly_np], True, color, 1, cv2.LINE_AA)
                
            elif type_ == 'SPHERE':
                obj = data
                r = obj.size / 2
                center_2d = self.project([(obj.x, obj.y, obj.z)], w, h)[0]
                z_dist = obj.z - self.camera_pos[2]
                if z_dist < 1: z_dist = 1
                r_screen = int(r * FOV / z_dist)
                cv2.circle(overlay, center_2d, r_screen, color, -1)
                cv2.circle(overlay, (center_2d[0]-r_screen//3, center_2d[1]-r_screen//3), r_screen//4, (255,255,255), -1)

        cv2.addWeighted(overlay, 0.4, img, 0.6, 0, img)
        
        # Cursor
        if cursor_3d is not None:
            cx, cy, cz = cursor_3d
            c2d = self.project([(cx, cy, cz)], w, h)[0]
            
            # Cursor Color
            c_col = (255, 255, 0)
            if "INDEX" in mode: c_col = (0, 255, 255) # Cyan (Repulsor Blue)
            if "MIDDLE" in mode: c_col = (0, 165, 255) # Orange (Jarvis)
            if "RING" in mode: c_col = (255, 0, 255) # Magenta
            
            # ARC REACTOR CURSOR
            # Inner Core
            cv2.circle(img, c2d, 5, (255, 255, 255), -1)
            # Inner Ring
            cv2.circle(img, c2d, 12, c_col, 2)
            # Outer Ring (Spinning effect simulated by segments)
            angle = (time.time() * 8) % 6.28
            off_x = int(math.cos(angle) * 18)
            off_y = int(math.sin(angle) * 18)
            cv2.line(img, (c2d[0]-off_x, c2d[1]-off_y), (c2d[0]+off_x, c2d[1]+off_y), c_col, 1)
            cv2.circle(img, c2d, 18, c_col, 1)



    def render_ui(self, img, mode):
        h, w, _ = img.shape
        # Color Theme: JARVIS Blue/Cyan
        hud_col = (255, 200, 0) # Cyan-ish Blue (BGR) -> Actually (0, 200, 255) is Orange? No BGR. (255,200,0) is Cyan/Web blue.
        hud_col = (255, 255, 0) # Cyan
        alert_col = (0, 0, 255) # Red
        
        # 1. JARVIS CORNERS
        l = 40
        t = 2
        # Top Left
        cv2.line(img, (20, 20), (20+l, 20), hud_col, t)
        cv2.line(img, (20, 20), (20, 20+l), hud_col, t)
        # Top Right
        cv2.line(img, (w-20, 20), (w-20-l, 20), hud_col, t)
        cv2.line(img, (w-20, 20), (w-20, 20+l), hud_col, t)
        # Bottom Left
        cv2.line(img, (20, h-20), (20+l, h-20), hud_col, t)
        cv2.line(img, (20, h-20), (20, h-20-l), hud_col, t)
        # Bottom Right
        cv2.line(img, (w-20, h-20), (w-20-l, h-20), hud_col, t)
        cv2.line(img, (w-20, h-20), (w-20, h-20-l), hud_col, t)
        
        # 2. STATUS HEADER
        cv2.putText(img, "STARK INDUSTRIES // PROTOTYPE SR-71", (40, 45), cv2.FONT_HERSHEY_PLAIN, 1, hud_col, 1)
        cv2.putText(img, f"SYSTEM ONLINE // SHAPE: {self.shapes[self.current_shape_idx]}", (40, 70), cv2.FONT_HERSHEY_PLAIN, 1, (255,255,255), 1)
        
        # 3. GESTURE MATRIX (Right Panel)
        panel_x = w - 220
        y = 100
        
        guides = [
            ("FIST", "ASSEMBLE", (0, 0, 255)),
            ("PINCH_INDEX", "MOVE (XYZ)", (255, 255, 0)),
            ("PINCH_MIDDLE", "SCULPT (Size+Rot)", (0, 255, 255)),
            ("PINCH_RING", "ROTATE (Locked)", (255, 0, 255)),
            ("TWO_HANDS", "CAM ZOOM", (100, 255, 100))
        ]
        
        for g_mode, label, g_col in guides:
            active = False
            if g_mode == mode: active = True
            if g_mode == "TWO_HANDS" and "TWO_HANDS" in mode: active = True
            
            # Dimmed text
            txt_col = (100, 100, 100)
            if active: 
                txt_col = (255, 255, 255)
                # Active Indicator
                cv2.line(img, (panel_x-10, y-5), (panel_x, y-5), g_col, 2)
                cv2.rectangle(img, (panel_x, y-15), (w-10, y+5), (0, 50, 50), -1)

            cv2.putText(img, label, (panel_x + 10, y), cv2.FONT_HERSHEY_PLAIN, 1, txt_col, 1)
            y += 30

        # 4. CENTER HUD (Targeting)
        cx, cy = w//2, h//2
        if mode == "NONE":
            cv2.circle(img, (cx, cy), 10, (50, 50, 50), 1)
            cv2.circle(img, (cx, cy), 200, (50, 50, 50), 1)
            cv2.line(img, (cx-210, cy), (cx-190, cy), (50,50,50), 1)
            cv2.line(img, (cx+190, cy), (cx+210, cy), (50,50,50), 1)
            cv2.putText(img, "AWAITING INPUT", (cx-60, cy+220), cv2.FONT_HERSHEY_PLAIN, 1, (100,100,100), 1)


# ---------------- LOGIC ----------------

def get_hand_data_advanced(res, idx=0):
    if idx >= len(res.multi_hand_landmarks): return None
    lm = res.multi_hand_landmarks[idx].landmark
    
    thumb = lm[4]
    index = lm[8]
    middle = lm[12]
    ring = lm[16]
    pinky = lm[20]
    wrist = lm[0]
    
    # 1. Distances for Pinch Detection
    d_index = math.hypot(index.x - thumb.x, index.y - thumb.y)
    d_middle = math.hypot(middle.x - thumb.x, middle.y - thumb.y)
    d_ring = math.hypot(ring.x - thumb.x, ring.y - thumb.y)
    
    # 2. Hand Position (Cursor) - Index Tip
    # Z-Depth based on Hand Scale (Wrist to Index MCP)
    # Closer hand = Larger scale = Positive Z (Closer)
    hand_scale = math.hypot(lm[5].x - lm[0].x, lm[5].y - lm[0].y)
    target_z = np.interp(hand_scale, [0.05, 0.25], [-1200, 600]) # Tuned for webcam range
    target_z = np.clip(target_z, -1200, 600)
    pos_x = (index.x - 0.5) * 2000
    pos_y = (index.y - 0.5) * 1200
    
    # 3. Hand Rotation Calculation (XR Grade)
    # Roll: Angle of line connecting Index MCP (5) and Pinky MCP (17) in XY Plane
    # Actually, Index MCP (5) to Pinky MCP (17) is cleaner than wrist
    p5 = lm[5]
    p17 = lm[17]
    dx = p17.x - p5.x
    dy = p17.y - p5.y
    angle_roll = math.atan2(dy, dx) # Approx roll
    
    # Pitch/Yaw: Wrist to Middle Finger MCP (9)
    p9 = lm[9]
    dx_w = p9.x - wrist.x
    dy_w = p9.y - wrist.y
    angle_yaw = dx_w * 4.0   # Horizontal tilt
    angle_pitch = dy_w * 4.0 # Vertical tilt
    
    rot_data = (angle_roll, angle_pitch, angle_yaw)
    
    # 4. Mode Detection
    mode = "NONE"
    fingers_folded = [lm[t].y > lm[t-2].y for t in [8, 12, 16, 20]] 
    
    pinch_strength = 0.0
    
    if all(fingers_folded):
        mode = "FIST"
    elif d_index < 0.08: # Slightly generous for grab
        mode = "PINCH_INDEX"
    elif d_middle < 0.15: # Wider range for scale control
        mode = "PINCH_MIDDLE"
        pinch_strength = d_middle # Pass raw distance for scaling
    elif d_ring < 0.1:
        mode = "PINCH_RING"
    elif not any(fingers_folded):
        mode = "OPEN"
        
    return mode, (pos_x, pos_y, target_z), (index.x, index.y), rot_data, pinch_strength

def main():
    engine = Engine()
    cap = cv2.VideoCapture(0)
    
    last_spawn = 0
    smooth_pos = np.array([0, 0, 0], dtype=np.float32)
    frame_count = 0
    
    # State tracking
    grab_offset = np.array([0,0,0], dtype=np.float32)
    
    # Relative Transform State
    initial_obj_scale = 100
    initial_pinch_dist = 0.1
    initial_obj_rot = (0,0,0) # rx, ry, rz
    initial_hand_rot = (0,0,0)
    
    # Track previous frame mode to detect "Rising Edge" (New Grab)
    last_mode = "NONE"
    
    print("Spatial Zero-G - Loaded")
    try:
        while True:
            success, frame = cap.read()
            if not success: break
            frame = cv2.flip(frame, 1)
            frame = cv2.resize(frame, (PROC_W, PROC_H))
            frame = cv2.convertScaleAbs(frame, alpha=0.7, beta=0)
            canvas = frame.copy()
            
            if frame_count % 2 == 0:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                res = hands.process(rgb)
                last_res = res
            else:
                res = last_res if 'last_res' in locals() else hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            
            engine.update()
            
            cursor_show = None
            mode = "NONE"
            
            if hasattr(res, 'multi_hand_landmarks') and res.multi_hand_landmarks:
                hand_data = get_hand_data_advanced(res, 0)
                if hand_data:
                    mode, pos_3d, screen_pos, rot_data, pinch_val = hand_data
                    smooth_pos += (np.array(pos_3d) - smooth_pos) * 0.4 # Faster tracking
                    cursor_show = smooth_pos
                    
                    roll, pitch, yaw = rot_data
                    
                    # --- TWO HAND ZOOM/SCALE ---
                    if len(res.multi_hand_landmarks) == 2:
                        h1 = get_hand_data_advanced(res, 0)
                        h2 = get_hand_data_advanced(res, 1)
                        if h1 and h2:
                            d = math.hypot(h1[2][0]-h2[2][0], h1[2][1]-h2[2][1])
                            if 'last_zoom_dist' not in locals(): last_zoom_dist = d
                            delta = d - last_zoom_dist
                            
                            # Global Camera Zoom Only
                            engine.camera_pos[2] += delta * 2000 
                            engine.camera_pos[2] = min(-200, max(-2500, engine.camera_pos[2]))
                                
                            last_zoom_dist = d
                            mode = "TWO_HANDS"
                    else:
                        if 'last_zoom_dist' in locals(): del last_zoom_dist

                    # --- ONE HAND GESTURES ---
                    # New Grab Dection
                    new_grab = (mode != last_mode) and ("PINCH" in mode)
                    
                    if mode == "FIST":
                        if time.time() - last_spawn > 0.5:
                            st = engine.shapes[engine.current_shape_idx]
                            obj = None
                            if st == "CUBE": obj = Cube(smooth_pos[0], smooth_pos[1], smooth_pos[2], 150)
                            elif st == "SPHERE": obj = Sphere(smooth_pos[0], smooth_pos[1], smooth_pos[2], 150)
                            elif st == "WALL": obj = Wall(smooth_pos[0], smooth_pos[1], smooth_pos[2], 250)
                            if obj: engine.objects.append(obj)
                            last_spawn = time.time()
                            
                    elif mode == "PINCH_INDEX":
                        # GRAB & MOVE (Position Only)
                        if not engine.selected_object:
                            min_d = 400
                            for obj in engine.objects:
                                c2d = engine.project([(obj.x, obj.y, obj.z)], PROC_W, PROC_H)[0]
                                m2d = engine.project([cursor_show], PROC_W, PROC_H)[0]
                                d = math.hypot(c2d[0]-m2d[0], c2d[1]-m2d[1])
                                if d < min_d:
                                    min_d = d
                                    engine.selected_object = obj
                        
                        if engine.selected_object:
                            # Initialize Offset
                            if new_grab:
                                 grab_offset = np.array([engine.selected_object.x, engine.selected_object.y, engine.selected_object.z]) - smooth_pos
                            
                            engine.selected_object.held = True
                            engine.selected_object.x = smooth_pos[0] + grab_offset[0]
                            engine.selected_object.y = smooth_pos[1] + grab_offset[1]
                            engine.selected_object.z = smooth_pos[2] + grab_offset[2]
                            engine.snap()
                            
                    elif mode == "PINCH_MIDDLE":
                        # SCULPT: Scale + POSE
                        if engine.selected_object:
                            engine.selected_object.held = True
                            
                            if new_grab:
                                initial_obj_scale = engine.selected_object.size
                                initial_pinch_dist = max(0.01, pinch_val)
                                initial_obj_rot = (engine.selected_object.rx, engine.selected_object.ry, engine.selected_object.rz)
                                initial_hand_rot = (pitch, yaw, roll)
                            
                            # A. Relative Scale
                            ratio = pinch_val / initial_pinch_dist
                            engine.selected_object.size = max(50, min(800, initial_obj_scale * ratio))
                            
                            # B. Relative Rotation
                            dr = roll - initial_hand_rot[2]
                            dp = pitch - initial_hand_rot[0]
                            dy = yaw - initial_hand_rot[1]
                            
                            engine.selected_object.rz = initial_obj_rot[2] + dr
                            engine.selected_object.rx = initial_obj_rot[0] + dp * 1.5
                            engine.selected_object.ry = initial_obj_rot[1] + dy * 1.5
                            
                    elif mode == "PINCH_MIDDLE": # Typo in duplicate ID? No, check next one.
                        pass
                            
                    elif mode == "PINCH_RING":
                        # PRECISE ROTATE (Rotation Only)
                        if engine.selected_object:
                            engine.selected_object.held = True
                            
                            if new_grab:
                                initial_obj_rot = (engine.selected_object.rx, engine.selected_object.ry, engine.selected_object.rz)
                                initial_hand_rot = (pitch, yaw, roll)
                            
                            dr = roll - initial_hand_rot[2]
                            dp = pitch - initial_hand_rot[0]
                            dy = yaw - initial_hand_rot[1]
                            
                            engine.selected_object.rz = initial_obj_rot[2] + dr
                            engine.selected_object.rx = initial_obj_rot[0] + dp * 1.5
                            engine.selected_object.ry = initial_obj_rot[1] + dy * 1.5
                            
                    else:
                        if engine.selected_object:
                            engine.selected_object.held = False
                            engine.selected_object = None
                            
                    if mode == "OPEN" and screen_pos[1] < 0.2:
                        if time.time() - engine.last_switch > 0.5:
                            engine.current_shape_idx = (engine.current_shape_idx + 1) % len(engine.shapes)
                            engine.last_switch = time.time()
                            
                    engine.render_cyber_hand(canvas, res.multi_hand_landmarks[0], mode)
            
            last_mode = mode # Update state

            engine.render(canvas, cursor_show, mode)
            
            # --- RENDER HELP UI ---
            engine.render_ui(canvas, mode)
            
            cv2.putText(canvas, f"FPS: {frame_count}", (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (100,255,100), 1)
            
            display_frame = cv2.resize(canvas, (DISP_W, DISP_H), interpolation=cv2.INTER_LINEAR)
            cv2.imshow("Spatial Zero-G", display_frame)
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
            frame_count += 1
            
    except Exception as e:
        import traceback
        traceback.print_exc()
        print(f"CRASH: {e}")
        input("Press Enter to close...")
        
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
