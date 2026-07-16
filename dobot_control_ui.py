"""
Dobot Vision & Control UI

A polished Tkinter front-end for a Dobot robotic arm that provides:
  - A live camera feed in a themed card
  - Start/Stop OBJECT DETECTION (contour-based placeholder)
  - Start/Stop COLOUR DETECTION (HSV-based, pick a target colour)
  - Start/Stop ArUco MARKER DETECTION (cv2.aruco, with optional pose estimation)
  - Jog controls for X / Y / Z movement, Home, and Gripper open/close
"""

import threading
import time
import tkinter as tk
from tkinter import ttk, colorchooser

import cv2
import numpy as np
from PIL import Image, ImageTk

from aruco_detection import detect_aruco

# =========================================================
# CONFIG
# =========================================================
DOBOT_PORT = None          # e.g. "COM3" or "/dev/ttyUSB0" — None = simulation mode
CAMERA_INDEX = 0            # webcam index
JOG_STEP_MM = 5              # distance moved per arrow-button click
FRAME_WIDTH, FRAME_HEIGHT = 640, 480

# =========================================================
# COLOUR THEME
# =========================================================
COL_BG = "#1e1f2e"          # app background
COL_PANEL = "#272a3d"       # card background
COL_PANEL_ALT = "#2f3350"   # secondary card
COL_TEXT = "#f2f2f7"
COL_MUTED = "#9a9dbd"
COL_ACCENT = "#7c5cff"       # purple accent
COL_GREEN = "#2ecc71"
COL_GREEN_DARK = "#1f9a54"
COL_RED = "#ff5d5d"
COL_RED_DARK = "#d43f3f"
COL_BLUE = "#4da3ff"
COL_BLUE_DARK = "#2f7fd6"
COL_ORANGE = "#ffb454"
COL_ORANGE_DARK = "#d9932f"
COL_TEAL = "#39d6c4"
COL_TEAL_DARK = "#26a596"
COL_DISABLED = "#4a4d63"


# =========================================================
# DOBOT ARM WRAPPER
# =========================================================
class ArmController:
    """Thin wrapper around pydobot. Falls back to a simulated arm
    (prints actions instead of moving) if no port is configured or
    the connection fails, so the UI is always usable for testing."""

    def __init__(self, port=None):
        self.simulated = True
        self.device = None
        self.pose = {"x": 200.0, "y": 0.0, "z": 50.0}
        self.gripper_open = True

        if port:
            try:
                import pydobot
                # >>> PLUG IN HERE: real connection
                self.device = pydobot.Dobot(port=port)
                self.simulated = False
            except Exception as exc:
                print(f"[ArmController] Could not connect to Dobot on {port}: {exc}")
                print("[ArmController] Falling back to simulation mode.")

    def move_relative(self, dx=0, dy=0, dz=0):
        self.pose["x"] += dx
        self.pose["y"] += dy
        self.pose["z"] += dz

        if self.simulated:
            print(f"[SIM] move_relative dx={dx} dy={dy} dz={dz} -> {self.pose}")
        else:
            # >>> PLUG IN HERE: real relative move
            x, y, z = self.pose["x"], self.pose["y"], self.pose["z"]
            self.device.move_to(x, y, z, 0, wait=False)

    def home(self):
        self.pose = {"x": 200.0, "y": 0.0, "z": 50.0}
        if self.simulated:
            print("[SIM] home()")
        else:
            # >>> PLUG IN HERE: real home command
            self.device.home()

    def move_to_pixel_target(self, cx, cy, frame_w, frame_h):
        """Example helper: convert a detected object's pixel position
        into a small arm nudge. Replace with your real pixel->mm
        calibration (e.g. a homography from a calibration routine)."""
        offset_x = (cx - frame_w / 2) / frame_w * JOG_STEP_MM * 2
        offset_y = (cy - frame_h / 2) / frame_h * JOG_STEP_MM * 2
        self.move_relative(dx=offset_y, dy=-offset_x)

    def toggle_gripper(self):
        self.gripper_open = not self.gripper_open
        state = "open" if self.gripper_open else "closed"
        if self.simulated:
            print(f"[SIM] gripper -> {state}")
        else:
            # >>> PLUG IN HERE: real gripper command
            self.device.grip(self.gripper_open)
        return state

    def close(self):
        if not self.simulated and self.device:
            self.device.close()


# =========================================================
# VISION HELPERS
# =========================================================
def detect_objects(frame):
 
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 50, 150)
    edges = cv2.dilate(edges, None, iterations=2)
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    detections = []
    annotated = frame.copy()
    for c in contours:
        if cv2.contourArea(c) < 800:
            continue
        x, y, w, h = cv2.boundingRect(c)
        cx, cy = x + w // 2, y + h // 2
        detections.append({"bbox": (x, y, w, h), "center": (cx, cy)})
        cv2.rectangle(annotated, (x, y), (x + w, y + h), (46, 204, 113), 2)
        cv2.circle(annotated, (cx, cy), 4, (255, 93, 93), -1)

    return annotated, detections


def detect_color(frame, target_bgr, tolerance=25):
    """HSV-based colour detection: masks pixels close to target_bgr and
    returns bounding info for the largest matching blob."""
    target = np.uint8([[target_bgr]])
    target_hsv = cv2.cvtColor(target, cv2.COLOR_BGR2HSV)[0][0]

    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    lower = np.array([max(0, int(target_hsv[0]) - tolerance), 80, 80])
    upper = np.array([min(179, int(target_hsv[0]) + tolerance), 255, 255])
    mask = cv2.inRange(hsv, lower, upper)
    mask = cv2.erode(mask, None, iterations=2)
    mask = cv2.dilate(mask, None, iterations=2)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    annotated = frame.copy()
    detection = None

    if contours:
        largest = max(contours, key=cv2.contourArea)
        if cv2.contourArea(largest) > 500:
            x, y, w, h = cv2.boundingRect(largest)
            cx, cy = x + w // 2, y + h // 2
            detection = {"bbox": (x, y, w, h), "center": (cx, cy)}
            cv2.rectangle(annotated, (x, y), (x + w, y + h), (77, 163, 255), 2)
            cv2.circle(annotated, (cx, cy), 4, (255, 93, 93), -1)

    return annotated, detection


# =========================================================
# STYLE HELPERS
# =========================================================
def make_button(parent, text, command, base, dark, width=16, state="normal"):
    """A colourful flat button with a hover effect, since plain ttk
    buttons don't take background colours well cross-platform."""
    btn = tk.Button(
        parent,
        text=text,
        command=command,
        bg=base,
        fg="#111111",
        activebackground=dark,
        activeforeground="#ffffff",
        relief="flat",
        bd=0,
        padx=14,
        pady=8,
        width=width,
        font=("Segoe UI", 10, "bold"),
        cursor="hand2" if state == "normal" else "arrow",
        state=state,
        disabledforeground="#d8d8e6",
    )

    def on_enter(_e):
        if btn["state"] != "disabled":
            btn.config(bg=dark)

    def on_leave(_e):
        if btn["state"] != "disabled":
            btn.config(bg=base)

    btn.bind("<Enter>", on_enter)
    btn.bind("<Leave>", on_leave)
    return btn


def card(parent, bg=COL_PANEL, **kwargs):
    return tk.Frame(parent, bg=bg, highlightbackground="#3a3d59",
                     highlightthickness=1, **kwargs)


# =========================================================
# MAIN APPLICATION
# =========================================================
class DobotUI:
    def __init__(self, root):
        self.root = root
        self.root.title("Dobot Vision & Control")
        self.root.configure(bg=COL_BG)
        self.root.resizable(True, True)
        try:
            self.root.state("zoomed")          # Windows / most Linux window managers
        except tk.TclError:
            self.root.attributes("-zoomed", True)   # macOS fallback

        self.arm = ArmController(DOBOT_PORT)

        self.cap = cv2.VideoCapture(CAMERA_INDEX)
        self.running = True
        self.mode = None  # None | "object" | "color" | "aruco"
        self.target_color_bgr = (0, 0, 255)  # default: red

        self._build_layout()

        self.video_thread = threading.Thread(target=self._video_loop, daemon=True)
        self.video_thread.start()

        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

    # ---------------------------------------------------
    # UI LAYOUT
    # ---------------------------------------------------
    def _build_layout(self):
        # ---- Header bar ----
        header = tk.Frame(self.root, bg=COL_ACCENT, height=56)
        header.pack(fill="x", side="top")
        header.pack_propagate(False)
        tk.Label(header, text="🤖  Dobot Vision & Control", bg=COL_ACCENT, fg="white",
                 font=("Segoe UI", 16, "bold")).pack(side="left", padx=20, pady=10)

        mode_note = "SIMULATION MODE" if self.arm.simulated else f"CONNECTED · {DOBOT_PORT}"
        tk.Label(header, text=mode_note, bg=COL_ACCENT, fg="#ecebff",
                 font=("Segoe UI", 9, "bold")).pack(side="right", padx=20)

  
        # SCROLLABLE CONTAINER
      
       
        scroll_container = tk.Frame(self.root, bg=COL_BG)
        scroll_container.pack(fill="both", expand=True)

        self.canvas = tk.Canvas(scroll_container, bg=COL_BG, highlightthickness=0)
        scrollbar = tk.Scrollbar(scroll_container, orient="vertical", command=self.canvas.yview)
        self.canvas.configure(yscrollcommand=scrollbar.set)

        self.canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")

        body = tk.Frame(self.canvas, bg=COL_BG)
        body_window = self.canvas.create_window((0, 0), window=body, anchor="nw")

        def _update_scrollregion(_event=None):
            self.canvas.configure(scrollregion=self.canvas.bbox("all"))

        def _resize_body_to_canvas(event):
            # keep the inner frame as wide as the visible canvas so the
            # left/right cards can still stretch horizontally
            self.canvas.itemconfig(body_window, width=event.width)

        body.bind("<Configure>", _update_scrollregion)
        self.canvas.bind("<Configure>", _resize_body_to_canvas)

        def _on_mousewheel(event):
            # Windows/Mac send event.delta; Linux sends Button-4/5 instead
            if event.num == 4:
                self.canvas.yview_scroll(-1, "units")
            elif event.num == 5:
                self.canvas.yview_scroll(1, "units")
            else:
                self.canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")

        self.canvas.bind_all("<MouseWheel>", _on_mousewheel)   # Windows / Mac
        self.canvas.bind_all("<Button-4>", _on_mousewheel)      # Linux scroll up
        self.canvas.bind_all("<Button-5>", _on_mousewheel)      # Linux scroll down

        content = tk.Frame(body, bg=COL_BG)
        content.pack(fill="both", expand=True, padx=16, pady=16)

        # =========================================================
        # LEFT CARD: camera + detection controls
        # =========================================================
        left = card(content)
        left.pack(side="left", fill="both", expand=True, padx=(0, 14))

        tk.Label(left, text="Live Camera", bg=COL_PANEL, fg=COL_TEXT,
                 font=("Segoe UI", 12, "bold")).pack(anchor="w", padx=16, pady=(14, 6))

        video_wrap = tk.Frame(left, bg="#000000", highlightbackground=COL_ACCENT,
                               highlightthickness=2)
        video_wrap.pack(padx=16)
        self.video_label = tk.Label(video_wrap, bg="black")
        self.video_label.pack()

        self.status_var = tk.StringVar(value="Mode: Idle")
        self.status_label = tk.Label(left, textvariable=self.status_var, bg=COL_PANEL,
                                      fg=COL_MUTED, font=("Segoe UI", 10, "bold"))
        self.status_label.pack(anchor="w", padx=16, pady=(10, 4))

        tk.Label(left, text="Detection Modes", bg=COL_PANEL, fg=COL_TEXT,
                 font=("Segoe UI", 11, "bold")).pack(anchor="w", padx=16, pady=(12, 6))

        detect_row = tk.Frame(left, bg=COL_PANEL)
        detect_row.pack(padx=16, fill="x")

        self.obj_btn = make_button(detect_row, "▶ Object Detection", self.toggle_object_detection,
                                    COL_GREEN, COL_GREEN_DARK, width=18)
        self.obj_btn.grid(row=0, column=0, padx=(0, 8), pady=4, sticky="w")

        self.color_btn = make_button(detect_row, "▶ Colour Detection", self.toggle_color_detection,
                                      COL_BLUE, COL_BLUE_DARK, width=18)
        self.color_btn.grid(row=0, column=1, pady=4, sticky="w")

        self.aruco_btn = make_button(detect_row, "▶ ArUco Detection", self.toggle_aruco_detection,
                                      COL_TEAL, COL_TEAL_DARK, width=18)
        self.aruco_btn.grid(row=1, column=0, pady=(4, 8), sticky="w")

        pick_row = tk.Frame(left, bg=COL_PANEL)
        pick_row.pack(padx=16, pady=(4, 10), fill="x")
        pick_btn = make_button(pick_row, "🎨 Pick Target Colour", self.pick_color,
                                COL_PANEL_ALT, "#3a3f66", width=18)
        pick_btn.pack(side="left")
        self.color_swatch = tk.Canvas(pick_row, width=28, height=28, bg="red",
                                       highlightbackground=COL_TEXT, highlightthickness=1)
        self.color_swatch.pack(side="left", padx=10)

        # =========================================================
        # RIGHT CARD: arm controls
        # =========================================================
        right = card(content, width=340)
        right.pack(side="left", fill="y")
        right.pack_propagate(False)

        tk.Label(right, text="Arm Movement", bg=COL_PANEL, fg=COL_TEXT,
                 font=("Segoe UI", 12, "bold")).pack(anchor="w", padx=16, pady=(14, 10))

        jog_card = card(right, bg=COL_PANEL_ALT)
        jog_card.pack(padx=16, pady=(0, 14), fill="x")

        jog = tk.Frame(jog_card, bg=COL_PANEL_ALT)
        jog.pack(pady=14)

        def jog_btn(parent, text, cmd):
            return make_button(parent, text, cmd, COL_BLUE, COL_BLUE_DARK, width=6)

        jog_btn(jog, "Y+", lambda: self.jog(dy=JOG_STEP_MM)).grid(row=0, column=1, pady=3)
        jog_btn(jog, "X-", lambda: self.jog(dx=-JOG_STEP_MM)).grid(row=1, column=0, padx=3)
        make_button(jog, "⌂ Home", self.go_home, COL_ACCENT, "#5f42d1", width=6).grid(row=1, column=1, padx=3)
        jog_btn(jog, "X+", lambda: self.jog(dx=JOG_STEP_MM)).grid(row=1, column=2, padx=3)
        jog_btn(jog, "Y-", lambda: self.jog(dy=-JOG_STEP_MM)).grid(row=2, column=1, pady=3)

        z_row = tk.Frame(jog_card, bg=COL_PANEL_ALT)
        z_row.pack(pady=(0, 14))
        jog_btn(z_row, "Z+", lambda: self.jog(dz=JOG_STEP_MM)).pack(side="left", padx=6)
        jog_btn(z_row, "Z-", lambda: self.jog(dz=-JOG_STEP_MM)).pack(side="left", padx=6)

        self.gripper_btn = make_button(right, "✋ Gripper: Open", self.toggle_gripper,
                                        COL_ORANGE, COL_ORANGE_DARK, width=20)
        self.gripper_btn.pack(padx=16, pady=(0, 16))

        tk.Label(right, text="Position", bg=COL_PANEL, fg=COL_TEXT,
                 font=("Segoe UI", 11, "bold")).pack(anchor="w", padx=16, pady=(4, 6))

        pose_card = card(right, bg=COL_PANEL_ALT)
        pose_card.pack(padx=16, fill="x")
        self.pose_var = tk.StringVar(value=self._pose_text())
        tk.Label(pose_card, textvariable=self.pose_var, bg=COL_PANEL_ALT, fg=COL_TEXT,
                 font=("Consolas", 11), justify="left", padx=12, pady=10).pack(anchor="w")

    def _pose_text(self):
        p = self.arm.pose
        return f"X: {p['x']:6.1f}\nY: {p['y']:6.1f}\nZ: {p['z']:6.1f}"

    # ---------------------------------------------------
    # DETECTION BUTTON HANDLERS
    # ---------------------------------------------------
    def _reset_detection_buttons(self):
        self.obj_btn.config(text="▶ Object Detection", bg=COL_GREEN)
        self.color_btn.config(text="▶ Colour Detection", bg=COL_BLUE)
        self.aruco_btn.config(text="▶ ArUco Detection", bg=COL_TEAL)

    def toggle_object_detection(self):
        if self.mode == "object":
            self.mode = None
            self.status_var.set("Mode: Idle")
            self._reset_detection_buttons()
        else:
            self._reset_detection_buttons()
            self.mode = "object"
            self.obj_btn.config(text="■ Stop Object Detection", bg=COL_RED)
            self.status_var.set("Mode: Object Detection")

    def toggle_color_detection(self):
        if self.mode == "color":
            self.mode = None
            self.status_var.set("Mode: Idle")
            self._reset_detection_buttons()
        else:
            self._reset_detection_buttons()
            self.mode = "color"
            self.color_btn.config(text="■ Stop Colour Detection", bg=COL_RED)
            self.status_var.set("Mode: Colour Detection")

    def toggle_aruco_detection(self):
        if self.mode == "aruco":
            self.mode = None
            self.status_var.set("Mode: Idle")
            self._reset_detection_buttons()
        else:
            self._reset_detection_buttons()
            self.mode = "aruco"
            self.aruco_btn.config(text="■ Stop ArUco Detection", bg=COL_RED)
            self.status_var.set("Mode: ArUco Detection")

    def pick_color(self):
        rgb, _ = colorchooser.askcolor(title="Pick target colour")
        if rgb:
            r, g, b = [int(c) for c in rgb]
            self.target_color_bgr = (b, g, r)
            self.color_swatch.config(bg=f"#{r:02x}{g:02x}{b:02x}")

    # ---------------------------------------------------
    # ARM BUTTON HANDLERS
    # ---------------------------------------------------
    def jog(self, dx=0, dy=0, dz=0):
        self.arm.move_relative(dx, dy, dz)
        self.pose_var.set(self._pose_text())

    def go_home(self):
        self.arm.home()
        self.pose_var.set(self._pose_text())

    def toggle_gripper(self):
        state = self.arm.toggle_gripper()
        icon = "✋" if state == "open" else "✊"
        self.gripper_btn.config(text=f"{icon} Gripper: {state.capitalize()}")

    # ---------------------------------------------------
    # VIDEO LOOP (runs in background thread)
    # ---------------------------------------------------
    def _video_loop(self):
        while self.running:
            ok, frame = self.cap.read()
            if not ok:
                time.sleep(0.05)
                continue

            frame = cv2.resize(frame, (FRAME_WIDTH, FRAME_HEIGHT))
            detection_center = None

            if self.mode == "object":
                frame, detections = detect_objects(frame)
                if detections:
                    detection_center = detections[0]["center"]
                    # >>> PLUG IN HERE: decide when/whether to move the arm
                    # e.g. self.arm.move_to_pixel_target(*detection_center, FRAME_WIDTH, FRAME_HEIGHT)

            elif self.mode == "color":
                frame, detection = detect_color(frame, self.target_color_bgr)
                if detection:
                    detection_center = detection["center"]
                    # >>> PLUG IN HERE: decide when/whether to move the arm
                    # e.g. self.arm.move_to_pixel_target(*detection_center, FRAME_WIDTH, FRAME_HEIGHT)

            elif self.mode == "aruco":
                frame, detections = detect_aruco(frame)
                if detections:
                    ids_found = ", ".join(str(d["id"]) for d in detections)
                    self.status_var.set(f"Mode: ArUco Detection — found ID(s) {ids_found}")
                    detection_center = detections[0]["center"]
                    # >>> PLUG IN HERE: decide when/whether to move the arm
                    # e.g. self.arm.move_to_pixel_target(*detection_center, FRAME_WIDTH, FRAME_HEIGHT)
                else:
                    self.status_var.set("Mode: ArUco Detection — no marker in view")

            img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            img = Image.fromarray(img)
            imgtk = ImageTk.PhotoImage(image=img)

            self.video_label.imgtk = imgtk
            self.video_label.configure(image=imgtk)

            time.sleep(0.03)

    # ---------------------------------------------------
    # CLEANUP
    # ---------------------------------------------------
    def _on_close(self):
        self.running = False
        time.sleep(0.1)
        if self.cap.isOpened():
            self.cap.release()
        self.arm.close()
        self.root.destroy()


if __name__ == "__main__":
    root = tk.Tk()
    app = DobotUI(root)
    root.mainloop()
