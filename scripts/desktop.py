"""Run python -m scripts.desktop from the PalmVector repository."""
import json
import tkinter as tk
from collections import deque
from datetime import datetime
from queue import Empty

import customtkinter as c
from PIL import Image, ImageTk
from scripts.communicate import phrases
from scripts.live_hybrid import name
from palmvector.speech import Speaker
from palmvector.ui.session import CUSTOM, Session, save, validated

BG, CARD, INK, SUB, MINT = "#0B1220","#152237","#F4F8FF","#AEC1D8","#65E4C0"
BLUE = "#253953"


def label(parent, text, size=15, color=INK, bold=False, **opts):
    return c.CTkLabel(parent,text=text,text_color=color,anchor="w",
        font=("Segoe UI", size, "bold" if bold else "normal"), **opts)


def button(parent, text, action, primary=False):
    return c.CTkButton(parent,text=text,command=action,height=40,width=125,
        font=("Segoe UI",14,"bold"),fg_color=MINT if primary else BLUE,
        text_color=BG if primary else INK,hover_color="#47BFA1" if primary else "#354D69")


class Desktop(c.CTk):
    def __init__(self):
        super().__init__()
        self.title("PalmVector  |  Communication")
        self.configure(fg_color=BG)
        self.geometry("1020x650")
        self.minsize(840,560)
        self.session = None
        self.speaker = Speaker()
        self.serial = 0
        self.history = deque(maxlen=30)
        self.defaults = phrases()
        self.messages = self.defaults.copy()
        warning = ""
        if CUSTOM.exists():
            try:
                self.messages = validated(json.loads(CUSTOM.read_text(encoding="utf-8")),self.defaults)
            except (OSError,ValueError):
                warning = "Saved phrases could not load. Using defaults."
        self.protocol("WM_DELETE_WINDOW",self.close)
        self.grid_columnconfigure(0,weight=1)
        self.grid_rowconfigure(1,weight=1)
        bar = c.CTkFrame(self,fg_color="transparent")
        bar.grid(row=0,column=0,sticky="ew",padx=22,pady=16)
        label(bar,"PalmVector",25,INK,True).pack(side="left")
        self.status = label(bar,"Camera off",14,SUB)
        self.status.pack(side="left",padx=20)
        self.camera = button(bar,"Start camera",self.toggle,True)
        self.camera.pack(side="right")
        self.edit = button(bar,"Edit phrases",self.editor)
        self.edit.pack(side="right",padx=12)
        self.voice = c.CTkSwitch(bar,text="Voice off",command=self.toggle_voice,
                                 progress_color="#247C68",width=105)
        self.voice.pack(side="right")
        body = c.CTkFrame(self,fg_color="transparent")
        body.grid(row=1,column=0,sticky="nsew",padx=22)
        body.grid_columnconfigure(0,weight=1)
        body.grid_rowconfigure(0,weight=1)
        live = c.CTkFrame(body,fg_color=CARD,corner_radius=16)
        live.grid(row=0,column=0,sticky="nsew",padx=(0,16))
        self.guide = label(live,"Start the camera, then show one hand.",15,SUB)
        self.guide.pack(side="bottom",fill="x",padx=18,pady=(0,12))
        self.progress = c.CTkProgressBar(live,height=7,progress_color=MINT,fg_color=BLUE)
        self.progress.set(0)
        self.progress.pack(side="bottom",fill="x",padx=18,pady=10)
        self.pose = label(live,"Waiting for camera",21,INK,True)
        self.pose.pack(side="bottom",fill="x",padx=18)
        self.preview = tk.Canvas(live,bg=BG,highlightthickness=0,width=1,height=1)
        self.preview.pack(fill="both",expand=True,padx=12,pady=12)
        self.blank()
        right = c.CTkFrame(body,fg_color=CARD,corner_radius=16,width=320)
        right.grid(row=0,column=1,sticky="ns")
        right.pack_propagate(False)
        label(right,"LAST MESSAGE",13,MINT,True).pack(fill="x",padx=18,pady=(16,2))
        self.text = label(right,"No message yet",26,INK,True,wraplength=280,justify="left")
        self.text.pack(fill="x",padx=18,pady=(0,14))
        label(right,"Session history",16,SUB,True).pack(fill="x",padx=18)
        button(right,"Clear history",self.clear).pack(side="bottom",fill="x",padx=16,pady=14)
        self.log = c.CTkTextbox(right,fg_color=CARD,text_color=INK,wrap="word",font=("Segoe UI",15))
        self.log.pack(fill="both",expand=True,padx=12,pady=4)
        self.log.configure(state="disabled")
        self.note = label(self,warning or "Local session   /   History clears on exit. Stop the camera to edit phrases.",13,SUB)
        self.note.grid(row=2,column=0,sticky="ew",padx=24,pady=9)
        self.after(30,self.poll)

    def blank(self):
        self.preview.delete("all")
        self.preview.create_text(24,24,text="Camera off",anchor="nw",fill=SUB,font=("Segoe UI",16))

    def toggle_voice(self):
        self.speaker.toggle()
        self.voice.configure(text="Voice on" if self.speaker.enabled else "Voice off")

    def toggle(self):
        if self.session:
            self.session.stop.set()
            self.camera.configure(state="disabled",text="Stopping...")
            if self.speaker.enabled:
                self.voice.deselect()
                self.toggle_voice()
            return
        self.note.configure(text="Hold for 0.6 seconds. Remove your hand to prepare the next message.")
        self.session = Session(self.messages)
        self.edit.configure(state="disabled")
        self.camera.configure(text="Stop camera")
        self.status.configure(text="Starting...")
        self.session.worker.start()

    def clear(self):
        self.history.clear()
        self.text.configure(text="No message yet")
        self.render_log()

    def render_log(self):
        self.log.configure(state="normal")
        self.log.delete("1.0","end")
        self.log.insert("1.0","\n\n".join(self.history))
        self.log.configure(state="disabled")

    def poll(self):
        s = self.session
        if s:
            while True:
                try:
                    kind, value = s.events.get_nowait()
                except Empty:
                    break
                if kind == "end":
                    self.session = None
                    self.blank()
                    self.status.configure(text="Camera off")
                    self.pose.configure(text="Waiting for camera")
                    self.guide.configure(text="Start the camera, then show one hand.")
                    self.progress.set(0)
                    self.camera.configure(text="Start camera",state="normal")
                    self.edit.configure(state="normal")
                    break
                if kind == "error":
                    print("Camera session:",value)
                    self.note.configure(text=value[:95])
                elif not s.stop.is_set():
                    self.serial += 1
                    text = self.messages[value]
                    self.text.configure(text=text)
                    self.history.appendleft(datetime.now().strftime("%H:%M:%S")+"    "+text)
                    self.render_log()
                    self.speaker.submit(self.serial,text)
            if self.session and s.frames and not s.stop.is_set():
                self.draw(*s.frames.pop())
        if self.speaker.failed and self.speaker.enabled:
            self.voice.configure(text="Voice error")
        elif self.speaker.enabled:
            self.voice.configure(text="Voice on")
        self.after(30,self.poll)

    def draw(self,rgb,side,code,progress,locked,fps,reason):
        w,h = self.preview.winfo_width(),self.preview.winfo_height()
        if min(w,h)<2:
            return
        image = Image.fromarray(rgb)
        ratio = min(w/image.width,h/image.height)
        self.photo = ImageTk.PhotoImage(image.resize((max(1,int(image.width*ratio)),
            max(1,int(image.height*ratio))),Image.Resampling.BILINEAR))
        self.preview.delete("all")
        self.preview.create_image(w//2,h//2,image=self.photo)
        self.status.configure(text=f"Live   {fps} FPS" if fps else "Live")
        self.pose.configure(text=f"{name(code)}    {side}")
        self.progress.set(1 if locked else progress)
        hint = "Remove your hand until ready" if locked else (
            f"Hold   {progress:.0%}" if progress else
            "Ready   /   Show one gesture" if reason in ("missing","ok") else reason.replace("_"," ").capitalize())
        self.guide.configure(text=hint)

    def editor(self):
        if self.session:
            return
        win = c.CTkToplevel(self)
        win.title("Edit phrases")
        win.geometry("510x565")
        win.transient(self)
        win.grab_set()
        win.configure(fg_color=BG)
        label(win,"One phrase per gesture",21,INK,True).pack(anchor="w",padx=20,pady=12)
        entries = {}
        for key in sorted(self.messages):
            line = c.CTkFrame(win,fg_color="transparent")
            line.pack(fill="x",padx=20,pady=5)
            label(line,name(key),14,width=135).pack(side="left")
            ent = c.CTkEntry(line,height=34)
            ent.pack(side="right",fill="x",expand=True)
            ent.insert(0,self.messages[key])
            entries[key] = ent
        info = label(win,"1 to 40 characters per phrase",13,SUB)
        info.pack(anchor="w",padx=20,pady=6)
        def apply():
            try:
                self.messages = save({k:e.get() for k,e in entries.items()},self.defaults)
            except (ValueError,OSError) as exc:
                info.configure(text=str(exc)[:60],text_color="#FFB59F")
                return
            self.note.configure(text="Phrases saved locally for the desktop app.")
            win.destroy()
        def reset():
            for k,e in entries.items():
                e.delete(0,"end")
                e.insert(0,self.defaults[k])
        button(win,"Save phrases",apply,True).pack(side="right",padx=20)
        button(win,"Use defaults",reset).pack(side="left",padx=20)

    def close(self):
        if self.session:
            self.session.stop.set()
        self.speaker.close()
        self.destroy()


if __name__ == "__main__":
    c.set_appearance_mode("dark")
    Desktop().mainloop()
