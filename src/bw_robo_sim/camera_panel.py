"""Live three-camera panel for the pick-and-place demo."""
import os
import numpy as np
from PIL import Image, ImageDraw

# Display names requested for the demo, mapped to MuJoCo camera names.
PANEL_CAMERAS = (
    ("env_cam", "env_cam", (640, 360)),
    ("left_wrist", "left_wrist", (480, 270)),
    ("right_wrist", "right_wrist", (480, 270)),
)


def render_camera_views(model, data, renderers):
    import mujoco
    option = mujoco.MjvOption()
    option.geomgroup[3] = 0
    # Hide TCP debug markers (site group 0), but keep the green plate
    # target, which is site group 1, visible in the demo camera panel.
    option.sitegroup[:] = 1
    option.sitegroup[0] = 0
    views = {}
    for label, camera, (w, h) in PANEL_CAMERAS:
        if label not in renderers:
            renderers[label] = mujoco.Renderer(model, height=h, width=w)
        renderer = renderers[label]
        renderer.update_scene(data, camera=camera, scene_option=option)
        views[label] = renderer.render().copy()
    return views


def compose_collage(views):
    env = Image.fromarray(views["env_cam"])
    left = Image.fromarray(views["left_wrist"])
    right = Image.fromarray(views["right_wrist"])
    width = max(env.width, left.width + right.width)
    height = env.height + max(left.height, right.height) + 28
    canvas = Image.new("RGB", (width, height), (18, 18, 18))
    draw = ImageDraw.Draw(canvas)
    canvas.paste(env, ((width - env.width) // 2, 22))
    draw.text((8, 4), "env_cam  640x360", fill=(255, 255, 255))
    y = 22 + env.height
    canvas.paste(left, (0, y + 22))
    canvas.paste(right, (left.width, y + 22))
    draw.text((8, y + 4), "left_wrist  480x270", fill=(255, 255, 255))
    draw.text((left.width + 8, y + 4), "right_wrist  480x270", fill=(255, 255, 255))
    return canvas


class CameraPanel:
    def __init__(self):
        if not os.environ.get("DISPLAY"):
            raise RuntimeError(
                "Three-camera panel needs a graphical display. "
                "On 208 run: DISPLAY=:0 XAUTHORITY=/run/user/1000/gdm/Xauthority ./scripts/demo.sh --viewer"
            )
        import tkinter as tk
        from PIL import ImageTk
        self.tk = tk
        self.ImageTk = ImageTk
        self.root = tk.Tk()
        self.root.title("std_v1 cameras: env_cam | left_wrist | right_wrist")
        self.label = tk.Label(self.root)
        self.label.pack()
        self.photo = None
        self.closed = False
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        self.root.update_idletasks()
        self.root.update()

    def _on_close(self):
        self.closed = True
        self.root.destroy()

    def update(self, views):
        if self.closed:
            return
        collage = compose_collage(views)
        self.photo = self.ImageTk.PhotoImage(collage)
        self.label.configure(image=self.photo)
        self.root.update_idletasks()
        self.root.update()

    def close(self):
        if not self.closed:
            self.closed = True
            try:
                self.root.destroy()
            except Exception:
                pass
