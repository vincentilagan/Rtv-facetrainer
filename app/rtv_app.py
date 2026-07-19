# RTV-Swapper
# Author: Vincent Ilagan @ Rich Talent Vision, RTV Software Development
"""The app. Everything is done from here, never from a terminal.

Harvest a character, watch what the scan is actually seeing, check a faceset
before it costs you a training run, then train the base.

The diagnostics panel is the point. A harvest that only prints numbers is how a
faceset full of mirrored faces, captioned foreheads and lumpy depth gets built for
weeks before anyone looks at it. Here you watch the weights land on the eyes, the
nose come forward, and the relight throw its shadow on the correct side.

Training gets the same treatment, for the same reason. The last build trained for
weeks while the identity was doing nothing, and it looked fine the whole time
because the losses were falling. So the two numbers that say whether identity is
actually landing are on screen, in words, while it runs.
"""
from __future__ import annotations

import json
import queue
import re
import subprocess
import sys
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox

APP = Path(__file__).resolve().parent
ROOT = APP.parent
ENGINE = ROOT / "engine"
DEFAULT_DATA = ROOT / "data"      # the default, not a rule: see self.data_dir
SETTINGS = APP / "settings.json"

# The base lives INSIDE the app and the user never touches it: it is machinery,
# not a deliverable. The .rtv is the deliverable, and it goes wherever the user
# wants (the Desktop by default) so it can be copied to another PC without ever
# digging through the app's folders.
# MediaPipe and TensorFlow Lite print startup warnings and repeating Google
# telemetry (clearcut) errors to stderr that no env var reliably silences on
# Windows. None of it is ours or an actual problem, so it is filtered out of the
# log here rather than shown and then explained every time.
_NOISE = ("clearcut", "FAILED_PRECONDITION", "Source Location Trace",
          "playlog/cplusplus", "XNNPACK", "feedback_manager", "face_landmarker_graph",
          "FaceBlendshapesGraph", "Created TensorFlow Lite", "gl_context",
          "landmark_projection_calculator", "Feedback manager")


def _is_noise(line: str) -> bool:
    s = line.strip()
    # glog/absl timestamped lines look like "W0000 00:00:1784... " or "I0000 ..."
    if len(s) > 6 and s[0] in "WIEF" and s[1:5].isdigit():
        return True
    return any(tok in s for tok in _NOISE)


BASE_DIR = ROOT / "models"
# Default the .rtv to the app's models folder, exactly as before. The point of the
# field is only that the user CAN point it at the Desktop for quick copying; it is
# not forced there.
DEFAULT_RTV_OUT = BASE_DIR

PY = next((p for p in (ROOT / ".venv" / "Scripts" / "python.exe",
                       ROOT / ".venv" / "bin" / "python") if p.exists()), Path(sys.executable))

BG = "#0d1014"; PANEL = "#151a21"; CARD = "#10161c"; LINE = "#26303a"
INK = "#e8eef2"; DIM = "#93a3b0"; ACCENT = "#4da3ff"; OK = "#39d98a"; WARN = "#ffb020"; BAD = "#ff6b6b"


class App:
    def __init__(self, root: tk.Tk):
        self.root = root
        root.title("RTV-FaceTraining")
        root.geometry("1240x820")
        root.configure(bg=BG)
        self.proc: subprocess.Popen | None = None
        self.q: queue.Queue = queue.Queue()
        self._img = None                  # keep a reference or Tk drops the image
        self._preview_seen = None

        s = {}
        if SETTINGS.exists():
            try:
                s = json.loads(SETTINGS.read_text(encoding="utf-8"))
            except Exception:
                s = {}
        # Where the crops live. Defaulted, never hardcoded: a faceset you cannot
        # find is a faceset you cannot check, and these grow to thousands of files.
        self.data_dir = tk.StringVar(value=s.get("data_dir") or str(DEFAULT_DATA))
        self.videos = tk.StringVar(value=s.get("videos", ""))
        self.name = tk.StringVar(value=s.get("name", ""))
        self.size = tk.StringVar(value=s.get("size", "768"))
        self.rate = tk.StringVar(value=s.get("rate", "6 / sec"))
        self.blur = tk.StringVar(value=s.get("blur", "Normal"))
        self.multi_people = tk.BooleanVar(value=s.get("multi_people", False))
        self.max_people = tk.StringVar(value=s.get("max_people", "5"))
        self.resume = tk.BooleanVar(value=True)
        self._rates = {"1 / sec": 1.0, "2 / sec": 2.0, "3 / sec": 3.0,
                       "6 / sec": 6.0, "12 / sec": 12.0, "Every frame": 999.0}
        self._blurs = {"Off": 0.0, "Light": 10.0, "Normal": 20.0, "Strict": 35.0}

        # Where the .rtv is saved. Defaults to the Desktop, the user's to change.
        self.rtv_out = tk.StringVar(value=s.get("rtv_out") or str(DEFAULT_RTV_OUT))
        self.t_size = tk.StringVar(value=s.get("t_size", "768"))
        self.t_batch = tk.StringVar(value=s.get("t_batch", "4"))
        self.t_epochs = tk.StringVar(value=s.get("t_epochs", "12"))
        # V3 material training is the production path. Legacy RGB training can
        # still be selected manually, but an old saved False must not silently
        # put a newly harvested character back on the patch-prone pipeline.
        self.pass_trainer = tk.BooleanVar(value=True)
        self.t_resume = tk.BooleanVar(value=True)
        # The user picks. Default is left blank until detection reports what this
        # PC actually has, so a machine with no GPU never starts out saying GPU.
        self.device = tk.StringVar(value=s.get("device", "CPU"))
        self.active_btn = None
        self._pending_character = None   # set when a base is being built before a .rtv

        self._build()
        self.refresh()
        self.root.after(120, self._drain)
        threading.Thread(target=self._detect_gpu, daemon=True).start()

    def _detect_gpu(self):
        """Ask the training python itself what it sees. Anything else is a guess."""
        try:
            r = subprocess.run(
                [str(PY), "-c", "import torch;print(torch.cuda.get_device_name(0) "
                 "if torch.cuda.is_available() else '')"],
                capture_output=True, text=True, timeout=40)
            name = r.stdout.strip()
        except Exception:
            name = ""
        self.q.put(json.dumps({"ev": "device_found", "name": name}))

    def _data(self) -> Path:
        """The crops folder currently in use.

        If the path points INSIDE a character folder (it has crops and a
        landmarks file), quietly use its parent: browsing one level too deep is
        easy to do and it made every character vanish from the list.
        """
        raw = self.data_dir.get().strip()
        d = Path(raw) if raw else DEFAULT_DATA
        # Only a folder that actually holds CROPS (landmarks.npz) is a character
        # folder. A plain _harvest.json is not enough: the crops root itself can
        # carry a state file, and treating that as nested sent crops to the parent.
        if (d / "landmarks.npz").exists():
            return d.parent
        return d

    def _faceset_size(self, d: Path) -> int | None:
        """Read the actual harvest size so training cannot silently mismatch it."""
        state = d / "_harvest.json"
        if state.exists():
            try:
                value = json.loads(state.read_text(encoding="utf-8")).get("size")
                if value:
                    return int(value)
            except (OSError, ValueError, TypeError):
                pass
        first = next(iter(sorted(d.glob("*.jpg"))), None)
        if first is not None:
            try:
                from PIL import Image
                with Image.open(first) as im:
                    return int(im.height)
            except Exception:
                pass
        return None

    @staticmethod
    def _safe_character_name(value: str, fallback: str = "character") -> str:
        """Make a readable Windows-safe label for folders and .rtv files."""
        value = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", value.strip())
        value = re.sub(r"\s+", " ", value).strip(" .")
        return value or fallback

    # ---- chrome ---------------------------------------------------------

    def _lbl(self, p, text, fg=INK, size=10, bold=False):
        return tk.Label(p, text=text, bg=p["bg"], fg=fg,
                        font=("Segoe UI", size, "bold" if bold else "normal"))

    def _btn(self, p, text, cmd, primary=False, danger=False):
        bg = ACCENT if primary else ("#3a1f26" if danger else "#2a323c")
        fg = "#04121f" if primary else (BAD if danger else INK)
        return tk.Button(p, text=text, command=cmd, bg=bg, fg=fg, relief="flat",
                         font=("Segoe UI", 10, "bold" if primary else "normal"),
                         padx=14, pady=7, cursor="hand2", activebackground=bg)

    def _row(self, p, label, var, cmd):
        tk.Label(p, text=label, bg=p["bg"], fg=DIM, font=("Segoe UI", 9)).pack(anchor="w", padx=14, pady=(8, 0))
        r = tk.Frame(p, bg=p["bg"]); r.pack(fill="x", padx=14, pady=(2, 0))
        tk.Entry(r, textvariable=var, bg="#0a0e12", fg=INK, insertbackground=INK,
                 relief="flat", font=("Segoe UI", 9)).pack(side="left", fill="x", expand=True, ipady=5)
        if cmd:
            self._btn(r, "Browse", cmd).pack(side="right", padx=(6, 0))

    def _build(self):
        head = tk.Frame(self.root, bg="#0a1017", height=58); head.pack(fill="x"); head.pack_propagate(False)
        tk.Label(head, text="RTV-FaceTraining", bg="#0a1017", fg=ACCENT,
                 font=("Segoe UI", 15, "bold")).pack(side="left", padx=18)
        tk.Label(head, text="Source-texture training -> float renderer -> tracked composite", bg="#0a1017", fg=DIM,
                 font=("Segoe UI", 9)).pack(side="left")
        # What the training will actually run on. Checked at launch against the
        # same python the training uses, so it is the truth, not a guess.
        self.device_lbl = tk.Label(head, text="checking GPU...", bg="#0a1017", fg=DIM,
                                   font=("Segoe UI", 9, "bold"))
        self.device_lbl.pack(side="right", padx=18)

        body = tk.Frame(self.root, bg=BG); body.pack(fill="both", expand=True)
        left = tk.Frame(body, bg=PANEL, width=380); left.pack(side="left", fill="y"); left.pack_propagate(False)
        right = tk.Frame(body, bg=BG); right.pack(side="left", fill="both", expand=True)

        # -- what goes IN. The source sits on top, the way work actually flows --
        self._lbl(left, "VIDEOS FOLDER (.mp4)", DIM, 9, True).pack(anchor="w", padx=14, pady=(14, 2))
        dr = tk.Frame(left, bg=PANEL); dr.pack(fill="x", padx=14)
        tk.Entry(dr, textvariable=self.videos, bg="#0a0e12", fg=INK, insertbackground=INK,
                 relief="flat", font=("Segoe UI", 8)).pack(side="left", fill="x", expand=True, ipady=4)
        self._btn(dr, "Browse", self.pick_videos).pack(side="right", padx=(4, 0))

        # -- characters --
        self._lbl(left, "CHARACTERS", DIM, 9, True).pack(anchor="w", padx=14, pady=(12, 4))
        self.chars = tk.Listbox(left, bg="#0a0e12", fg=INK, selectbackground="#1d3a52",
                                relief="flat", height=7, font=("Segoe UI", 9))
        self.chars.pack(fill="x", padx=14)
        r = tk.Frame(left, bg=PANEL); r.pack(fill="x", padx=14, pady=6)
        self._btn(r, "Refresh", self.refresh).pack(side="left", fill="x", expand=True, padx=(0, 3))
        self._btn(r, "Inspect", self.inspect).pack(side="left", fill="x", expand=True, padx=3)
        self._btn(r, "Delete", self.delete, danger=True).pack(side="left", fill="x", expand=True, padx=(3, 0))
        r2 = tk.Frame(left, bg=PANEL); r2.pack(fill="x", padx=14, pady=(0, 6))
        self.sep_btn = self._btn(r2, "Separate existing mixed folder", self.separate_people)
        self.sep_btn.pack(fill="x", expand=True)

        self._build_right(right)

        # -- the two jobs. Both use the GPU, so only one runs at a time --
        tabs = tk.Frame(left, bg=PANEL); tabs.pack(fill="x", padx=14, pady=(16, 0))
        self.tab_btns = {}
        for key, text in (("harvest", "1. HARVEST"), ("train", "2. TRAIN")):
            b = tk.Button(tabs, text=text, relief="flat", cursor="hand2",
                          font=("Segoe UI", 9, "bold"), pady=6,
                          command=lambda k=key: self._tab(k))
            b.pack(side="left", fill="x", expand=True, padx=(0, 4))
            self.tab_btns[key] = b

        holder = tk.Frame(left, bg=PANEL); holder.pack(fill="both", expand=True)
        harv = tk.Frame(holder, bg=PANEL)
        trn = tk.Frame(holder, bg=PANEL)
        self.tabs = {"harvest": harv, "train": trn}

        self._build_harvest(harv)
        self._build_train(trn)
        self._tab("harvest")

    def _tab(self, key):
        for k, f in self.tabs.items():
            f.pack_forget()
            on = k == key
            self.tab_btns[k].config(bg=ACCENT if on else "#1b222b",
                                    fg="#04121f" if on else DIM,
                                    activebackground=ACCENT if on else "#1b222b")
        self.tabs[key].pack(fill="both", expand=True)

    def _build_harvest(self, left):
        # Where the crops COME OUT. Lives with the job that writes them.
        tk.Label(left, text="Crops folder (output)", bg=PANEL, fg=DIM,
                 font=("Segoe UI", 9)).pack(anchor="w", padx=14, pady=(8, 0))
        dr = tk.Frame(left, bg=PANEL); dr.pack(fill="x", padx=14, pady=(2, 0))
        tk.Entry(dr, textvariable=self.data_dir, bg="#0a0e12", fg=INK, insertbackground=INK,
                 relief="flat", font=("Segoe UI", 8)).pack(side="left", fill="x", expand=True, ipady=4)
        self._btn(dr, "Open", self.open_data).pack(side="right", padx=(4, 0))
        self._btn(dr, "Browse", self.pick_data).pack(side="right", padx=(4, 0))
        self._row(left, "Character name", self.name, None)

        o = tk.Frame(left, bg=PANEL); o.pack(fill="x", padx=14, pady=(10, 0))
        for text, var, opts in (("Face size", self.size, ("512", "768", "1024")),
                                ("Faces/sec", self.rate, tuple(self._rates)),
                                ("Reject blur", self.blur, tuple(self._blurs))):
            c = tk.Frame(o, bg=PANEL); c.pack(side="left", padx=(0, 10))
            tk.Label(c, text=text, bg=PANEL, fg=DIM, font=("Segoe UI", 8)).pack(anchor="w")
            tk.OptionMenu(c, var, *opts).pack(anchor="w")
        tk.Checkbutton(left, text="Resume (skip videos already done)", variable=self.resume,
                       bg=PANEL, fg=DIM, selectcolor=PANEL, activebackground=PANEL,
                       activeforeground=DIM, font=("Segoe UI", 9)).pack(anchor="w", padx=12, pady=(6, 0))
        multi = tk.Frame(left, bg=PANEL); multi.pack(fill="x", padx=12, pady=(5, 0))
        tk.Checkbutton(multi, text="Multiple people: separate automatically",
                       variable=self.multi_people, bg=PANEL, fg=INK, selectcolor=PANEL,
                       activebackground=PANEL, activeforeground=INK,
                       font=("Segoe UI", 9, "bold")).pack(side="left")
        tk.Label(multi, text="max", bg=PANEL, fg=DIM, font=("Segoe UI", 8)).pack(side="left", padx=(8, 3))
        tk.OptionMenu(multi, self.max_people, "2", "3", "5", "8").pack(side="left")
        tk.Label(left, text="Harvest at the biggest size you may ever train at. Downscaling later is "
                            "free; detail thrown away is gone. But do not go above the real face size "
                            "in the footage, that only upscales blur.",
                 bg=PANEL, fg=DIM, font=("Segoe UI", 8), wraplength=350,
                 justify="left").pack(anchor="w", padx=14, pady=(4, 0))

        r = tk.Frame(left, bg=PANEL); r.pack(fill="x", padx=14, pady=12)
        self.go = self._btn(r, "Harvest", self.harvest, primary=True)
        self.go.pack(side="left", fill="x", expand=True, padx=(0, 4))
        self.stop_btn = self._btn(r, "Stop", self.stop, danger=True)
        self.stop_btn.pack(side="right", padx=(4, 0))
        self.stop_btn.config(state="disabled")

        st = tk.Frame(left, bg=PANEL); st.pack(fill="x", padx=14)
        self.kept_lbl = self._lbl(st, "kept 0", OK, 11, True); self.kept_lbl.pack(side="left")
        self.rej_lbl = self._lbl(st, "rejected 0", WARN, 10); self.rej_lbl.pack(side="left", padx=14)
        self.vid_lbl = self._lbl(left, "", DIM, 8); self.vid_lbl.pack(anchor="w", padx=14)

        # The one number that tells you whether to let it run. A few bad frames
        # are normal. A quarter of them means the tracking is wrong for this
        # footage, and every crop after that is wasted time.
        self.track_lbl = self._lbl(left, "", OK, 10, True)
        self.track_lbl.pack(anchor="w", padx=14, pady=(6, 0))
        self.verdict = self._lbl(left, "", DIM, 9)
        self.verdict.pack(anchor="w", padx=14)

    def _build_train(self, left):
        # The same crops folder the harvest writes: there the output, here the
        # input. Shown in both tabs so neither ever points somewhere invisible.
        tk.Label(left, text="Crops folder (input)", bg=PANEL, fg=DIM,
                 font=("Segoe UI", 9)).pack(anchor="w", padx=14, pady=(8, 0))
        dr = tk.Frame(left, bg=PANEL); dr.pack(fill="x", padx=14, pady=(2, 0))
        tk.Entry(dr, textvariable=self.data_dir, bg="#0a0e12", fg=INK, insertbackground=INK,
                 relief="flat", font=("Segoe UI", 8)).pack(side="left", fill="x", expand=True, ipady=4)
        self._btn(dr, "Browse", self.pick_data).pack(side="right", padx=(4, 0))
        self._row(left, "Where the .rtv is saved", self.rtv_out, self.pick_out)
        self._row(left, "Character name (.rtv filename)", self.name, None)
        tk.Label(left, text="This name is written into the .rtv metadata and used for the exported filename. "
                            "Example: President_Ramos.rtv — do not leave it as data_1 unless that is intentional.",
                 bg=PANEL, fg=DIM, font=("Segoe UI", 8), wraplength=350,
                 justify="left").pack(anchor="w", padx=14, pady=(2, 0))

        o = tk.Frame(left, bg=PANEL); o.pack(fill="x", padx=14, pady=(10, 0))
        for text, var, opts in (("Face size", self.t_size, ("256", "512", "768", "1024")),
                                ("Batch (requested)", self.t_batch, ("1", "2", "4", "6", "8")),
                                ("Epochs (full passes)", self.t_epochs, ("8", "12", "20", "40", "80", "200"))):
            c = tk.Frame(o, bg=PANEL); c.pack(side="left", padx=(0, 10))
            tk.Label(c, text=text, bg=PANEL, fg=DIM, font=("Segoe UI", 8)).pack(anchor="w")
            tk.OptionMenu(c, var, *opts).pack(anchor="w")
        gpu_row = tk.Frame(left, bg=PANEL); gpu_row.pack(anchor="w", fill="x", padx=12, pady=(6, 0))
        tk.Label(gpu_row, text="Run on", bg=PANEL, fg=DIM, font=("Segoe UI", 9)).pack(side="left")
        self.device_menu = tk.OptionMenu(gpu_row, self.device, "CPU", "GPU")
        self.device_menu.config(font=("Segoe UI", 9))
        self.device_menu.pack(side="left", padx=(6, 0))
        self.gpu_hint = tk.Label(gpu_row, text="checking hardware...", bg=PANEL, fg=DIM,
                                 font=("Segoe UI", 8))
        self.gpu_hint.pack(side="left", padx=(8, 0))
        tk.Label(left, text="Character .rtv: fresh reference-texture training (Resume is not used)",
                 bg=PANEL, fg=DIM, font=("Segoe UI", 9)).pack(anchor="w", padx=12, pady=(0, 0))
        tk.Checkbutton(left, text="Lighting-neutral material trainer (real skin + age + eyes)",
                       variable=self.pass_trainer, anchor="w", bg=PANEL, fg=INK,
                       activebackground=PANEL, activeforeground=INK,
                       selectcolor=CARD, relief="flat", highlightthickness=0,
                       font=("Segoe UI", 9)).pack(anchor="w", padx=10, pady=(4, 0))
        tk.Label(left, text="Train at the size you harvested at. The app locks this automatically "
                            "when a character is selected. Every character in the crops folder "
                            "is trained at once: they are not competing, they are teaching the model "
                            "what a face is. More people makes every one of them better. At 768px, "
                            "the engine may reduce the requested batch to fit GPU memory.",
                 bg=PANEL, fg=DIM, font=("Segoe UI", 8), wraplength=350,
                 justify="left").pack(anchor="w", padx=14, pady=(4, 0))

        r = tk.Frame(left, bg=PANEL); r.pack(fill="x", padx=14, pady=(12, 4))
        self.train_go = self._btn(r, "Train Character (.rtv)", self.train_character, primary=True)
        self.train_go.pack(side="left", fill="x", expand=True, padx=(0, 4))
        self.train_stop = self._btn(r, "Stop", self.stop, danger=True)
        self.train_stop.pack(side="right", padx=(4, 0))
        self.train_stop.config(state="disabled")
        tk.Label(left, text="Press this. It writes <Name>.rtv for the SELECTED character. "
                            "The very first time, it builds the base by itself first (one "
                            "time only), then makes the .rtv. You never press anything else.",
                 bg=PANEL, fg=DIM, font=("Segoe UI", 8), wraplength=350,
                 justify="left").pack(anchor="w", padx=14)

        st = tk.Frame(left, bg=PANEL); st.pack(fill="x", padx=14)
        self.ep_lbl = self._lbl(st, "epoch 0", INK, 11, True); self.ep_lbl.pack(side="left")
        self.step_lbl = self._lbl(st, "", DIM, 9); self.step_lbl.pack(side="left", padx=14)

        # The two numbers that matter, in words. Losses falling proves nothing:
        # the last build's losses fell beautifully for weeks while the face never
        # changed. "moved" is how far the swap is from a plain rebuild, and
        # "id acc" is whether the critic reads it as the right person.
        self.id_lbl = self._lbl(left, "", DIM, 10, True)
        self.id_lbl.pack(anchor="w", padx=14, pady=(6, 0))
        self.id_verdict = self._lbl(left, "", DIM, 9, )
        self.id_verdict.pack(anchor="w", padx=14)
        self.loss_lbl = self._lbl(left, "", DIM, 8)
        self.loss_lbl.pack(anchor="w", padx=14, pady=(4, 0))

    def _build_right(self, right):
        self._lbl(right, "WHAT THE SCAN SEES", DIM, 9, True).pack(anchor="w", padx=14, pady=(14, 4))
        self.canvas = tk.Canvas(right, bg=CARD, highlightthickness=1,
                                highlightbackground=LINE, height=430)
        self.canvas.pack(fill="x", padx=14)
        self._empty("Harvest a character and the diagnostics appear here.")

        self._lbl(right, "LOG", DIM, 9, True).pack(anchor="w", padx=14, pady=(12, 4))
        self.log = tk.Text(right, bg="#0a0e12", fg="#c9d1d9", relief="flat",
                           font=("Consolas", 9), wrap="word", height=10)
        self.log.pack(fill="both", expand=True, padx=14, pady=(0, 14))

    def _empty(self, msg):
        self.canvas.delete("all")
        self.canvas.create_text(520, 210, text=msg, fill=DIM, font=("Segoe UI", 10))

    def _write(self, s):
        self.log.insert("end", s + "\n")
        self.log.see("end")

    # ---- characters -----------------------------------------------------

    def refresh(self):
        self.chars.delete(0, "end")
        if not self._data().exists():
            return
        for d in sorted(p for p in self._data().iterdir() if p.is_dir()):
            # _preview.jpg is not a crop
            n = len([p for p in d.glob("*.jpg") if not p.name.startswith("_")])
            if not n:
                continue
            st = d / "_harvest.json"
            size = "?"
            if st.exists():
                try:
                    size = json.loads(st.read_text(encoding="utf-8")).get("size", "?")
                except Exception:
                    pass
            self.chars.insert("end", f"{d.name}   {n} crops @ {size}")

    def _selected(self) -> Path | None:
        s = self.chars.curselection()
        if not s:
            return None
        return self._data() / self.chars.get(s[0]).split("   ")[0]

    def inspect(self):
        """Look at a faceset that already exists, without harvesting again."""
        d = self._selected()
        if d is None:
            messagebox.showinfo("Pick a character", "Select a character first.")
            return
        p = d / "_preview.jpg"
        if p.exists():
            self._show(p)
            self._write(f"\nshowing the last scan preview for {d.name}")
        else:
            self._write(f"\n{d.name} has no preview yet. Harvest it to build one.")
        st = d / "_harvest.json"
        if st.exists():
            j = json.loads(st.read_text(encoding="utf-8"))
            self._write(json.dumps({k: v for k, v in j.items() if k != "videos_done"}, indent=2))

    def delete(self):
        d = self._selected()
        if d is None:
            return
        n = len(list(d.glob("*.jpg")))
        if messagebox.askyesno("Delete", f"Delete {d.name} and its {n} crops?\n\n{d}"):
            import shutil
            shutil.rmtree(d, ignore_errors=True)
            self._write(f"deleted {d.name}")
            self.refresh()

    def separate_people(self):
        """After harvesting, split a folder that holds several people into one
        folder per person. Recognises each face; no video is re-read."""
        if self.proc and self.proc.poll() is None:
            messagebox.showinfo("Busy", "A job is already running. Stop it first.")
            return
        d = self._selected()
        if d is None:
            messagebox.showinfo("Pick a folder",
                                "Select the harvested folder in the list, then Separate people.")
            return
        if not messagebox.askyesno(
                "Separate people",
                f"Split {d.name} into one folder per person? Crops are moved, none lost. "
                f"Can take a few minutes on a big folder."):
            return
        cmd = [str(PY), str(ENGINE / "cluster.py"), "--dir", str(d)]
        self.log.delete("1.0", "end")
        self._write(f"separating people in {d.name}...\n")
        self._empty("recognising faces...")
        self.go.config(state="disabled")
        self.stop_btn.config(state="normal")
        threading.Thread(target=self._run, args=(cmd,), daemon=True).start()

    # ---- harvest --------------------------------------------------------

    def pick_data(self):
        p = filedialog.askdirectory(title="Where crops are kept",
                                    initialdir=self.data_dir.get() or str(DEFAULT_DATA))
        if p:
            self.data_dir.set(p)
            self._save()
            self.refresh()
            self._write(f"crops folder -> {p}")

    def open_data(self):
        """Open it in Explorer. You should never have to hunt for your own crops."""
        d = self._data()
        d.mkdir(parents=True, exist_ok=True)
        import os
        os.startfile(str(d))

    def pick_videos(self):
        p = filedialog.askdirectory(title="Folder of .mp4 for ONE character")
        if p:
            self.videos.set(p)
            if not self.name.get().strip():
                self.name.set(Path(p).name)

    def pick_out(self):
        p = filedialog.askdirectory(title="Where the .rtv is saved",
                                    initialdir=self.rtv_out.get() or str(DEFAULT_RTV_OUT))
        if p:
            self.rtv_out.set(p)
            self._save()

    def _save(self):
        try:
            SETTINGS.write_text(json.dumps({
                "data_dir": self.data_dir.get(),
                "videos": self.videos.get(), "name": self.name.get(),
                "size": self.size.get(), "rate": self.rate.get(), "blur": self.blur.get(),
                "multi_people": self.multi_people.get(), "max_people": self.max_people.get(),
                "rtv_out": self.rtv_out.get(), "t_size": self.t_size.get(),
                "t_batch": self.t_batch.get(), "t_epochs": self.t_epochs.get(),
                "pass_trainer": self.pass_trainer.get(),
                "device": self.device.get(),
            }, indent=2), encoding="utf-8")
        except Exception:
            pass

    def harvest(self):
        if self.proc and self.proc.poll() is None:
            return
        v = self.videos.get().strip()
        if not v or not Path(v).exists():
            messagebox.showwarning("Videos", "Pick a folder of .mp4 first.")
            return
        name = self._safe_character_name(self.name.get(), Path(v).name)
        out = self._data() / name
        self._save()

        cmd = [str(PY), str(ENGINE / "harvest.py"),
               "--videos", v, "--out", str(out), "--name", name,
               "--size", self.size.get(),
               "--fps", str(self._rates.get(self.rate.get(), 6.0)),
               "--min-sharp", str(self._blurs.get(self.blur.get(), 20.0)),
               "--preview-every", "25"]
        if self.pass_trainer.get():
            cmd.append("--raw-material")
            self._write("material v3 harvest: raw aligned RGB, no baked colour-mask patch\n")
        if self.multi_people.get():
            cmd += ["--cluster", "--max-faces", self.max_people.get()]
            self._write(f"multi-person mode: up to {self.max_people.get()} faces; creating separate folders\n")
        elif self.resume.get():
            cmd.append("--resume")

        self.log.delete("1.0", "end")
        self._write(f"harvesting {name}\n")
        self._empty("scanning...")
        self.go.config(state="disabled")
        self.stop_btn.config(state="normal")
        self._preview_seen = None
        self.active_btn = self.go
        threading.Thread(target=self._run, args=(cmd,), daemon=True).start()

    # ---- train ----------------------------------------------------------

    def train_character(self):
        """The daily job: one selected character -> <Name>.rtv on the base."""
        if self.proc and self.proc.poll() is None:
            messagebox.showinfo("Busy", "A job is already running. Stop it first.")
            return
        d = self._selected()
        if d is None:
            messagebox.showinfo("Pick a character",
                                "Select in the CHARACTERS list who to fit. Only their "
                                "folder is used; nobody else is needed.")
            return
        harvest_size = self._faceset_size(d)
        if harvest_size is None:
            messagebox.showwarning("Harvest size unknown",
                                   "This character has no readable harvest size. Inspect the crops first.")
            return
        # Do not allow a 768px harvest to be silently trained with a 512px
        # geometry setting. The training dataset can rescale landmarks, but the
        # highest-frequency detail is still lost before the generator sees it.
        self.t_size.set(str(harvest_size))
        self._save()
        # The visible input controls the exported label. If it is blank, use the
        # selected folder name; never silently export another data_1/data_2 name.
        name = self._safe_character_name(self.name.get(), d.name)
        self.name.set(name)
        # Selected character -> its own generator .rtv, from its own folder alone.
        # The identity is the person's measured anatomy; no base, no other people.
        # The .rtv lands in the Model library the main app reads.
        rtv_dir = self.rtv_out.get().strip() or str(BASE_DIR / "Model")
        trainer = "train_char_passes.py" if self.pass_trainer.get() else "train_char.py"
        cmd = [str(PY), str(ENGINE / trainer),
               "--dir", str(d), "--out", rtv_dir, "--name", name,
               "--size", self.t_size.get(), "--batch", self.t_batch.get(),
               "--epochs", self.t_epochs.get(), "--preview-every", "100",
               "--device", "cuda" if self.device.get() == "GPU" else "cpu"]
        self.log.delete("1.0", "end")
        mode = "lighting-neutral material v3" if self.pass_trainer.get() else "standard"
        self._write(f"training {d.name} as {name} -> {name}.rtv [{mode}]  ({harvest_size}px, {self.t_epochs.get()} full epochs)\n")
        self._launch_train(cmd)

    def _start_character(self, name, out):
        self._save()
        rtv_dir = self.rtv_out.get().strip() or str(BASE_DIR)
        cmd = [str(PY), str(ENGINE / "train.py"),
               "--data", str(self._data()), "--out", str(out), "--only", name,
               "--rtv-out", rtv_dir,
               "--size", self.t_size.get(), "--batch", self.t_batch.get(),
               "--epochs", self.t_epochs.get(), "--preview-every", "100",
               "--device", "cuda" if self.device.get() == "GPU" else "cpu"]
        self.log.delete("1.0", "end")
        self._write(f"fitting {name} -> {name}.rtv  (saved to {rtv_dir})\n")
        self._launch_train(cmd)

    def _start_base(self, out):
        self._save()
        cmd = [str(PY), str(ENGINE / "train.py"),
               "--data", str(self._data()), "--out", str(out),
               "--size", self.t_size.get(), "--batch", self.t_batch.get(),
               "--epochs", self.t_epochs.get(), "--preview-every", "100",
               "--device", "cuda" if self.device.get() == "GPU" else "cpu"]
        if self.t_resume.get():
            cmd.append("--resume")
        self.log.delete("1.0", "end")
        self._write("building the base (one time)\n")
        self._launch_train(cmd)

    def _launch_train(self, cmd):
        self._write(" ".join(cmd) + "\n")
        self._empty("starting...")
        self.train_go.config(state="disabled")
        self.train_stop.config(state="normal")
        self.active_btn = self.train_go
        threading.Thread(target=self._run, args=(cmd,), daemon=True).start()

    def _identity(self, moved: float, acc: float, step: int):
        """Say plainly whether the identity is landing.

        This is the number the last build needed and did not have. Measured on it:
        a real identity vector moved the output 16/255 while random noise moved it
        36-53, which means the generator was ignoring identity entirely. Nothing in
        the losses said so. It has to be on screen, in words, while it runs.

        Early on everything is noise, so no verdict is given until the model has
        had a fair chance to show one.
        """
        self.id_lbl.config(text=f"identity moved {moved:.1f}/255   critic reads it right {acc * 100:.0f}%")
        if step < 400:
            self.id_verdict.config(text="too early to judge. Give it a few hundred steps.", fg=DIM)
        elif moved < 3.0:
            self.id_lbl.config(fg=BAD)
            self.id_verdict.config(text="STOP. The face is barely changing: identity is not landing. "
                                        "This is the old failure, do not let it run overnight.", fg=BAD)
        elif moved < 8.0 or acc < 0.5:
            self.id_lbl.config(fg=WARN)
            self.id_verdict.config(text="weak but moving. Watch the third preview panel.", fg=WARN)
        else:
            self.id_lbl.config(fg=OK)
            self.id_verdict.config(text="identity is landing. Let it run.", fg=OK)

    def _run(self, cmd):
        try:
            self.proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                         text=True, bufsize=1, cwd=str(ENGINE))
            for line in self.proc.stdout:
                self.q.put(line.rstrip("\n"))
        except Exception as e:
            self.q.put(json.dumps({"ev": "error", "message": str(e)}))
        finally:
            self.q.put("__DONE__")

    def stop(self):
        # Stopping cancels a queued auto-character run too, so hitting Stop during
        # base-building does not surprise you with a character run afterwards.
        self._pending_character = None
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            self._write("\nstopped. Progress is saved; Resume continues from here.")

    # ---- events ---------------------------------------------------------

    def _drain(self):
        try:
            while True:
                self._handle(self.q.get_nowait())
        except queue.Empty:
            pass
        self.root.after(120, self._drain)

    def _show(self, path: Path):
        """Draw the diagnostics panel, scaled to the canvas."""
        try:
            from PIL import Image, ImageTk
        except ImportError:
            self._write("(install pillow to see the preview: pip install pillow)")
            return
        try:
            im = Image.open(path)
        except Exception:
            return
        cw = max(self.canvas.winfo_width(), 400)
        ch = max(self.canvas.winfo_height(), 300)
        r = min(cw / im.width, ch / im.height)
        im = im.resize((max(1, int(im.width * r)), max(1, int(im.height * r))), Image.LANCZOS)
        self._img = ImageTk.PhotoImage(im)
        self.canvas.delete("all")
        self.canvas.create_image(cw // 2, ch // 2, image=self._img)

    def _tracking(self, rate: float, n: int):
        """Say plainly whether to let this run finish.

        The tracking points are what the replacement face gets fitted to. When
        they are wrong the crop still LOOKS like a face, so nothing else
        complains: this number is the only warning you get, and it has to be
        readable at a glance while the thing is running.
        """
        pct = rate * 100
        if rate < 0.10:
            self.track_lbl.config(text=f"tracking OK   {n} dropped  ({pct:.0f}%)", fg=OK)
            self.verdict.config(text="let it run", fg=DIM)
        elif rate < 0.25:
            self.track_lbl.config(text=f"tracking POOR   {n} dropped  ({pct:.0f}%)", fg=WARN)
            self.verdict.config(text="watch the preview. Profiles and fast turns do this.", fg=WARN)
        else:
            self.track_lbl.config(text=f"tracking BAD   {n} dropped  ({pct:.0f}%)", fg=BAD)
            self.verdict.config(text="STOP. Over a quarter is being thrown away: this footage is "
                                     "not being tracked properly.", fg=BAD)

    def _handle(self, line: str):
        if line == "__DONE__":
            self.go.config(state="normal")
            self.train_go.config(state="normal")
            self.stop_btn.config(state="disabled")
            self.train_stop.config(state="disabled")
            self.refresh()
            # The base just finished as part of a one-click character run: now make
            # the .rtv it was building toward, without the user pressing anything.
            if self._pending_character:
                name = self._pending_character
                self._pending_character = None
                out = BASE_DIR
                if (out / "base.pt").exists():
                    self._write(f"\nbase ready. Now making {name}.rtv...\n")
                    self._start_character(name, out)
                else:
                    self._write("\nbase did not finish, so the character was not made. "
                                "Press Train Character again to resume.")
            return
        if not line.startswith("{"):
            if line.strip() and not _is_noise(line):
                self._write(line)
            return
        try:
            e = json.loads(line)
        except Exception:
            self._write(line)
            return

        k = e.get("ev")
        if k == "prepare_start":
            self._empty("Preparing lighting-neutral skin materials...")
            self._write("preparing the harvested skin materials before epoch 0...")
            return
        if k == "passes_start":
            self._empty(f"Building material passes: 0 / {e.get('missing', '?')}")
            self._write(f"building {e.get('missing', '?')} missing material passes (one-time cache)...")
            return
        if k == "passes_progress":
            done, total = e.get("done", 0), e.get("of", "?")
            self._empty(f"Building material passes: {done} / {total}")
            self._write(f"  material passes {done}/{total}")
            return
        if k == "fuse_start":
            self._empty(f"Fusing clean skin references: 0 / {e.get('candidates', '?')}")
            self._write("selecting and fusing clean neutral skin references...")
            return
        if k == "fuse_progress":
            done, total = e.get("done", 0), e.get("of", "?")
            self._empty(f"Fusing clean skin references: {done} / {total}")
            return
        if k == "fuse_ready":
            self._write(f"  neutral reference ready from {e.get('references', '?')} clean views")
            return
        if k == "bank_start":
            self._empty(f"Building pose bank: 0 / {e.get('candidates', '?')}")
            self._write(f"building pose bank from {e.get('candidates', '?')} sampled crops "
                        f"(not all {e.get('total', '?')})...")
            return
        if k == "bank_progress":
            done, total = e.get("done", 0), e.get("of", "?")
            self._empty(f"Building pose bank: {done} / {total}")
            return
        if k == "bank_ready":
            self._write(f"  pose bank ready: {e.get('views', '?')} views")
            return
        if k == "clustering":
            self._write(f"recognising {e['faces']} faces...")
            return
        if k == "clusters":
            self._write(f"found {e['found']} people, keeping {e['kept']}  sizes {e.get('sizes')}")
            return
        if k == "person":
            self._write(f"  {e['name']}: {e['crops']} crops")
            return
        if k == "finish" and "people" in e:
            self._write(f"\ndone. Separated into {e['people']} people.")
            self.refresh()
            return
        if k == "finish" and "refs" in e:
            self._write(f"\n{e.get('message','')}")
            self.train_go.config(state="normal")
            self.train_stop.config(state="disabled")
            return
        if k == "device_found":
            name = e.get("name", "")
            if name:
                # A GPU is here, so offer it and default to it, but the menu stays
                # the user's to change to CPU whenever they want.
                self.device_lbl.config(text=f"GPU available: {name}", fg=OK)
                self.gpu_hint.config(text=f"GPU: {name}")
                self.device.set("GPU")
            else:
                # No GPU on this PC. Lock the choice to CPU so it cannot be set to
                # something that is not here.
                self.device_lbl.config(text="No GPU on this PC", fg=WARN)
                self.gpu_hint.config(text="no GPU found, CPU only")
                self.device.set("CPU")
                self.device_menu.config(state="disabled")
            return
        if k == "device":
            on = e.get("device") == "cuda"
            self._write(f"running on: {e.get('name', e.get('device'))}")
            self.device_lbl.config(text=(f"GPU: {e.get('name')}" if on else e.get("name", "CPU")),
                                   fg=OK if on else WARN)
            return
        if k == "start" and "characters" in e:
            self._write(f"{e['n']} characters, {e['crops']} crops, {e['size']}px, "
                        f"batch {e['batch']} on {e['device']}")
            self._write("  " + ", ".join(e["characters"]))
            self._write(f"  model {e['model']}\n")
        elif k == "batch":
            self._write(e["message"])
        elif k == "resumed":
            self._write(f"continuing from epoch {e['epoch']}\n")
        elif k == "step":
            self.ep_lbl.config(text=f"epoch {e['epoch']}")
            self.step_lbl.config(text=f"step {e['step']}   {e['mins']} min")
            if "moved" in e and "id_acc" in e:
                self._identity(e["moved"], e["id_acc"], e["step"])
                detail = (f"critic {e.get('d', 0)}   gen {e.get('g', 0)}   "
                          f"recon {e.get('recon', 0)}   who {e.get('who', 0)}   "
                          f"texture {e.get('fm', 0)}")
            else:
                # train_char.py has a deliberately smaller event schema: it
                # trains one identity directly and therefore has no base-level
                # moved/id_acc/who fields. The old UI indexed those keys and
                # crashed on the first character-training step.
                self.id_lbl.config(text="character identity training active", fg=OK)
                self.id_verdict.config(text="watch the preview; the exported .rtv will include automatic pipeline metadata.", fg=DIM)
                detail = (f"critic {e.get('d', 0)}   gen {e.get('g', 0)}   "
                          f"recon {e.get('recon', 0)}")
            self.loss_lbl.config(text=detail)
        elif k == "epoch_done":
            self._write(f"  epoch {e['epoch']} saved")
        elif k == "finish" and "epochs" in e:
            self._write(f"\ntraining done. Base written to {e['out']}")
        elif k == "start" and "name" in e:
            self._write(f"training character {e['name']}: {e['crops']} crops, "
                        f"{e['size']}px, batch {e['batch']} on {e['device']}\n")
        elif k == "start":
            # Harvest start events carry the character/video schema. Keep this
            # branch defensive because old harvest folders may have older state.
            self._write(f"{e.get('character', e.get('name', 'harvest'))}: "
                        f"{e.get('todo', '?')} of {e.get('videos', '?')} videos to do")
            self._write(f"  alignment {e.get('alignment', '?')}   detector {e.get('detector', '?')}")
            self._write(f"  colour {e.get('colour', '?')}   anatomy {e.get('anatomy', '?')}   size {e.get('size', '?')}\n")
        elif k == "refused":
            self._write("\n" + "=" * 58)
            self._write("REFUSED. " + e["message"])
            self._write("=" * 58)
        elif k == "reconciled":
            self._write("\n" + e["message"] + "\n")
        elif k == "video":
            self.vid_lbl.config(text=f"video {e['index']}/{e['of']}  {e['name']}  "
                                     f"({e['fps']}fps, every {e['stride']} frames)")
        elif k == "progress":
            self.kept_lbl.config(text=f"kept {e['kept']}")
            self.rej_lbl.config(text=f"rejected {e['rejected']}")
            self._tracking(e.get("tracking_rate", 0.0), e.get("bad_tracking", 0))
        elif k == "preview":
            self._show(Path(e["path"]))
        elif k == "video_done":
            self._write(f"  {e['name']}: +{e['kept']}  (total {e['total']})")
        elif k == "finish":
            self._write("\n" + e.get("message", "done"))
            if "breakdown" in e:
                self._write("  " + json.dumps(e["breakdown"]))
        elif k == "error":
            self._write("ERROR: " + e.get("message", ""))


def main():
    root = tk.Tk()
    App(root)
    root.mainloop()


if __name__ == "__main__":
    main()
