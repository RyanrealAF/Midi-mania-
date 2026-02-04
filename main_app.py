import tkinter as tk
import customtkinter as ctk
import math
import threading
import os
import sys
import numpy as np
from PIL import Image, ImageTk
from pathlib import Path
from tkinter import filedialog

# --- Backend Imports with Mock Mode ---
try:
    from spleeter.separator import Separator
    from basic_pitch.inference import predict_and_save
    import soundfile as sf
    BACKEND_AVAILABLE = True
except ImportError:
    BACKEND_AVAILABLE = False
    print("Warning: ML libraries (spleeter, basic-pitch) not found. UI running in Mock Mode.")

# --- Configuration & Theme ---
ctk.set_appearance_mode("Dark")
ctk.set_default_color_theme("blue")

COLOR_BG = "#121212"
COLOR_PANEL = "#1e1e1e"
COLOR_DRUM_ACCENT = "#00E5FF"  # Cyan for Drums/Fader
COLOR_THRESHOLD = "#FF4081"    # Pink for Threshold Mode
COLOR_TEXT = "#E0E0E0"

class RotaryKnob(ctk.CTkCanvas):
    def __init__(self, master, width=180, height=180, command=None, start_val=0.5, **kwargs):
        super().__init__(master, width=width, height=height, bg=COLOR_BG, highlightthickness=0, **kwargs)
        self.command = command
        self.value = start_val
        self.width = width
        self.height = height
        self.center_x = width // 2
        self.center_y = height // 2
        self.radius = (min(width, height) // 2) - 20
        self.last_y = 0

        self.bind("<Button-1>", self.on_click)
        self.bind("<B1-Motion>", self.on_drag)
        self.draw()

    def on_click(self, event):
        self.last_y = event.y

    def on_drag(self, event):
        # Vertical drag: up increases, down decreases
        delta = (self.last_y - event.y) * 0.005
        self.value = max(0.0, min(1.0, self.value + delta))
        self.last_y = event.y
        self.draw()
        if self.command:
            self.command(self.value)

    def draw(self):
        self.delete("all")

        # Determine color based on app mode
        mode = getattr(self.master.master, "mode", "FADER")
        accent_color = COLOR_DRUM_ACCENT if mode == "FADER" else COLOR_THRESHOLD

        # Track background
        self.create_arc(20, 20, self.width-20, self.height-20, start=-45, extent=270,
                        style=tk.ARC, width=12, outline="#333333")

        # Active track
        extent = self.value * 270
        self.create_arc(20, 20, self.width-20, self.height-20, start=225, extent=-extent,
                        style=tk.ARC, width=12, outline=accent_color)

        # Knob Body
        self.create_oval(40, 40, self.width-40, self.height-40, fill="#252525", outline="#444", width=2)

        # Indicator line
        angle = math.radians(225 - extent)
        x2 = self.center_x + (self.radius - 10) * math.cos(angle)
        y2 = self.center_y - (self.radius - 10) * math.sin(angle)
        self.create_line(self.center_x, self.center_y, x2, y2, fill=accent_color, width=4, capstyle=tk.ROUND)

        # Percentage text
        self.create_text(self.center_x, self.center_y + 10, text=f"{int(self.value * 100)}%",
                        fill="white", font=("Roboto", 16, "bold"))

class WaveformCanvas(ctk.CTkCanvas):
    def __init__(self, master, width=560, height=80, **kwargs):
        super().__init__(master, width=width, height=height, bg="#0a0a0a", highlightthickness=0, **kwargs)
        self.width = width
        self.height = height
        self.draw_placeholder()

    def draw_placeholder(self):
        self.delete("all")
        self.create_line(0, self.height/2, self.width, self.height/2, fill="#333", width=1)
        self.create_text(self.width/2, self.height/2, text="NO AUDIO LOADED", fill="#444", font=("Roboto", 10))

    def draw_waveform(self, data):
        self.delete("all")
        if data is None or len(data) == 0:
            self.draw_placeholder()
            return

        # Normalize data
        max_val = np.max(np.abs(data)) or 1
        data = data / max_val

        # Downsample for visualization
        step = max(1, len(data) // self.width)
        sampled = data[::step]

        points = []
        for x, val in enumerate(sampled):
            if x >= self.width: break
            y_offset = val * (self.height / 2 - 5)
            points.append(x)
            points.append(self.height / 2 - y_offset)

        if len(points) >= 4:
            self.create_line(points, fill=COLOR_DRUM_ACCENT, width=1)

class StemMixerColumn(ctk.CTkFrame):
    def __init__(self, master, label_text, **kwargs):
        super().__init__(master, fg_color=COLOR_PANEL, corner_radius=10, **kwargs)

        self.label = ctk.CTkLabel(self, text=label_text, font=("Roboto", 13, "bold"), text_color=COLOR_TEXT)
        self.label.pack(pady=(10, 5))

        # Sliders container
        self.slider_frame = ctk.CTkFrame(self, fg_color="transparent")
        self.slider_frame.pack(padx=10, pady=5, fill="x")

        # Volume Slider
        self.vol_frame = ctk.CTkFrame(self.slider_frame, fg_color="transparent")
        self.vol_frame.pack(side="left", expand=True)
        self.slider_vol = ctk.CTkSlider(self.vol_frame, orientation="vertical", height=120,
                                        progress_color=COLOR_DRUM_ACCENT, width=16)
        self.slider_vol.set(0.7)
        self.slider_vol.pack()
        ctk.CTkLabel(self.vol_frame, text="VOL", font=("Roboto", 9)).pack()

        # Sensitivity Slider
        self.sens_frame = ctk.CTkFrame(self.slider_frame, fg_color="transparent")
        self.sens_frame.pack(side="right", expand=True)
        self.slider_sens = ctk.CTkSlider(self.sens_frame, orientation="vertical", height=120,
                                         progress_color=COLOR_THRESHOLD, width=16)
        self.slider_sens.set(0.5)
        self.slider_sens.pack()
        ctk.CTkLabel(self.sens_frame, text="SENS", font=("Roboto", 9)).pack()

        # Signal Presence indicator (Color Box)
        self.indicator_label = ctk.CTkLabel(self, text="SIGNAL", font=("Roboto", 8))
        self.indicator_label.pack(pady=(5, 0))
        self.indicator = ctk.CTkFrame(self, height=10, width=50, fg_color="#333", corner_radius=2)
        self.indicator.pack(pady=(0, 10))

    def set_signal(self, active):
        color = "#00FF00" if active else "#333"
        self.indicator.configure(fg_color=color)

class DrumExtractApp(ctk.CTk):
    def __init__(self):
        super().__init__()
        self.title("DrumExtract // Audio-to-MIDI")
        self.geometry("650x850")
        self.configure(fg_color=COLOR_BG)

        self.mode = "FADER"  # "FADER" or "THRESHOLD"
        self.input_file = None
        self.is_processing = False

        self.setup_ui()

    def setup_ui(self):
        # --- Header Section ---
        self.header = ctk.CTkFrame(self, fg_color="transparent")
        self.header.pack(fill="x", padx=30, pady=20)

        self.title_lbl = ctk.CTkLabel(self.header, text="DRUMEXTRACT", font=("Roboto", 24, "bold"), text_color=COLOR_DRUM_ACCENT)
        self.title_lbl.pack(side="left")

        self.btn_load = ctk.CTkButton(self.header, text="LOAD AUDIO", command=self.load_audio,
                                     fg_color="#2c2c2c", hover_color="#3c3c3c", width=120)
        self.btn_load.pack(side="right", padx=10)

        self.waveform = WaveformCanvas(self)
        self.waveform.pack(padx=30, pady=(0, 20))

        # --- Centerpiece ---
        self.center_frame = ctk.CTkFrame(self, fg_color="transparent")
        self.center_frame.pack(pady=10)

        self.knob = RotaryKnob(self.center_frame, command=self.on_knob_change)
        self.knob.pack()

        self.mode_switch = ctk.CTkSwitch(self.center_frame, text="MODE: FADER", command=self.toggle_mode,
                                        progress_color=COLOR_THRESHOLD, text_color=COLOR_TEXT)
        self.mode_switch.pack(pady=20)

        # --- Stem Mixer ---
        self.mixer_label = ctk.CTkLabel(self, text="STEM MIXER", font=("Roboto", 14, "bold"), text_color="#888")
        self.mixer_label.pack()

        self.mixer_frame = ctk.CTkFrame(self, fg_color="transparent")
        self.mixer_frame.pack(fill="x", padx=30, pady=10)

        self.col_vocals = StemMixerColumn(self.mixer_frame, "VOCALS")
        self.col_vocals.pack(side="left", expand=True, padx=5)

        self.col_bass = StemMixerColumn(self.mixer_frame, "BASS")
        self.col_bass.pack(side="left", expand=True, padx=5)

        self.col_other = StemMixerColumn(self.mixer_frame, "OTHER")
        self.col_other.pack(side="left", expand=True, padx=5)

        # --- Export Section ---
        self.btn_export = ctk.CTkButton(self, text="PROCESS & EXPORT MIDI", command=self.start_processing,
                                       fg_color=COLOR_DRUM_ACCENT, text_color="#000", font=("Roboto", 16, "bold"),
                                       height=50, hover_color="#00B8D4")
        self.btn_export.pack(fill="x", padx=100, pady=30)

        self.status_lbl = ctk.CTkLabel(self, text="READY", font=("Roboto", 11), text_color="#555")
        self.status_lbl.pack(side="bottom", pady=10)

    def toggle_mode(self):
        if self.mode_switch.get() == 1:
            self.mode = "THRESHOLD"
            self.mode_switch.configure(text="MODE: THRESHOLD")
        else:
            self.mode = "FADER"
            self.mode_switch.configure(text="MODE: FADER")
        self.knob.draw()

    def on_knob_change(self, val):
        # Backend logic for knob value changes would go here
        pass

    def load_audio(self):
        file_path = filedialog.askopenfilename(filetypes=[("Audio Files", "*.wav *.mp3 *.flac")])
        if file_path:
            self.input_file = file_path
            self.status_lbl.configure(text=f"LOADED: {os.path.basename(file_path)}", text_color=COLOR_DRUM_ACCENT)

            # Draw waveform (Mock if soundfile is missing)
            if BACKEND_AVAILABLE:
                try:
                    data, samplerate = sf.read(file_path)
                    if len(data.shape) > 1:
                        data = data[:, 0] # Mono
                    self.waveform.draw_waveform(data)
                except Exception as e:
                    print(f"Error reading audio: {e}")
                    self.waveform.draw_waveform(np.random.uniform(-0.5, 0.5, 1000))
            else:
                self.waveform.draw_waveform(np.random.uniform(-0.5, 0.5, 1000))

    def start_processing(self):
        if not self.input_file:
            self.status_lbl.configure(text="ERROR: PLEASE LOAD AN AUDIO FILE FIRST", text_color="#FF5252")
            return

        if self.is_processing:
            return

        self.is_processing = True
        self.btn_export.configure(state="disabled", text="PROCESSING...")
        self.status_lbl.configure(text="SEPARATING STEMS...", text_color=COLOR_DRUM_ACCENT)

        threading.Thread(target=self.run_backend, daemon=True).start()

    def run_backend(self):
        try:
            output_dir = os.path.join(os.path.dirname(self.input_file), "DrumExtract_Output")
            os.makedirs(output_dir, exist_ok=True)

            if BACKEND_AVAILABLE:
                # 1. Spleeter Separation
                separator = Separator('spleeter:4stems')
                separator.separate_to_file(self.input_file, output_dir)

                # Spleeter output path
                base_name = Path(self.input_file).stem
                drum_wav = os.path.join(output_dir, base_name, "drums.wav")

                if os.path.exists(drum_wav):
                    self.after(0, lambda: self.status_lbl.configure(text="GENERATING MIDI..."))

                    # 2. Basic Pitch Conversion
                    predict_and_save(
                        audio_path_list=[drum_wav],
                        output_directory=output_dir,
                        save_midi=True,
                        sonify_midi=False,
                        save_model_outputs=False,
                        save_notes=False
                    )

                    self.after(0, lambda: self.status_lbl.configure(text=f"SUCCESS! SAVED TO: {output_dir}", text_color="#00C853"))
                else:
                    self.after(0, lambda: self.status_lbl.configure(text="ERROR: DRUM STEM NOT FOUND", text_color="#FF5252"))
            else:
                # Mock Mode Simulation
                import time
                time.sleep(2)
                self.after(0, lambda: self.status_lbl.configure(text="[MOCK] STEMS SEPARATED"))
                time.sleep(1.5)
                self.after(0, lambda: self.status_lbl.configure(text="[MOCK] MIDI GENERATED"))
                time.sleep(1)
                self.after(0, lambda: self.status_lbl.configure(text=f"MOCK SUCCESS! (ML DEPS MISSING)", text_color=COLOR_THRESHOLD))

        except Exception as e:
            self.after(0, lambda e=e: self.status_lbl.configure(text=f"ERROR: {str(e)}", text_color="#FF5252"))
        finally:
            self.is_processing = False
            self.after(0, lambda: self.btn_export.configure(state="normal", text="PROCESS & EXPORT MIDI"))

if __name__ == "__main__":
    app = DrumExtractApp()
    app.mainloop()
