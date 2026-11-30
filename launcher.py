import http.client
import json
import os
import queue
import socket
import subprocess
import sys
import threading
import time
import tkinter as tk
import webbrowser
from pathlib import Path

from app import SERVICE_ID

PROJECT_DIR = Path(__file__).resolve().parent
HOST = "127.0.0.1"
PORT = 8000
ADDRESS = f"http://{HOST}:{PORT}"
READY_MESSAGE = "__ZHIHENG_SERVICE_READY__"


def inspect_port():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        try:
            probe.bind((HOST, PORT))
            return "free"
        except OSError as exc:
            if exc.winerror not in {10013, 10048}:
                raise

    connection = http.client.HTTPConnection(HOST, PORT, timeout=1)
    try:
        connection.request("GET", "/api/health")
        response = connection.getresponse()
        body = response.read(8192)
    except (OSError, http.client.HTTPException):
        return "occupied"
    finally:
        connection.close()

    try:
        health = json.loads(body)
    except (ValueError, UnicodeDecodeError):
        return "occupied"
    if (response.status == 200 and isinstance(health, dict)
            and health.get("service") == SERVICE_ID and health.get("status") == "ok"):
        return "running"
    return "occupied"


def serve():
    import uvicorn

    from app.main import app

    config = uvicorn.Config(app, host=HOST, port=PORT, log_level="info", access_log=False)
    server = uvicorn.Server(config)

    def wait_for_stop():
        sys.stdin.read(1)
        server.should_exit = True

    def report_ready():
        while not server.started and not server.should_exit:
            time.sleep(0.1)
        if server.started:
            print(READY_MESSAGE, flush=True)

    threading.Thread(target=wait_for_stop, daemon=True).start()
    threading.Thread(target=report_ready, daemon=True).start()
    server.run()


class Launcher:
    def __init__(self, window):
        self.window = window
        self.events = queue.Queue()
        self.stop_requested = threading.Event()
        self.process = None
        self.worker = None
        self.state = "stopped"
        self.closing = False
        self._build_window()
        self.window.protocol("WM_DELETE_WINDOW", self.close)
        self.window.after(100, self._poll_events)
        self.window.after(100, self.start)

    def _build_window(self):
        self.window.title("知衡 · 知识库启动器")
        self.window.geometry("720x570")
        self.window.minsize(650, 510)
        self.window.configure(bg="#f3f6f4")

        outer = tk.Frame(self.window, bg="#f3f6f4", padx=30, pady=24)
        outer.pack(fill="both", expand=True)

        header = tk.Frame(outer, bg="#f3f6f4")
        header.pack(fill="x", pady=(0, 22))
        brand = tk.Canvas(header, width=42, height=42, bg="#f3f6f4", highlightthickness=0)
        brand.pack(side="left", padx=(0, 13))
        brand.create_oval(1, 1, 41, 41, fill="#236b55", outline="")
        for x, height in ((12, 12), (19, 20), (26, 15)):
            brand.create_rectangle(x, 30 - height, x + 4, 30, fill="white", outline="")
        heading = tk.Frame(header, bg="#f3f6f4")
        heading.pack(side="left", fill="x", expand=True)
        tk.Label(heading, text="知衡", font=("Microsoft YaHei UI", 17, "bold"),
                 fg="#1b3028", bg="#f3f6f4").pack(anchor="w")
        tk.Label(heading, text="企业知识库启动器", font=("Microsoft YaHei UI", 9),
                 fg="#74847b", bg="#f3f6f4").pack(anchor="w")

        card = tk.Frame(outer, bg="white", padx=22, pady=20, highlightbackground="#e0e9e3", highlightthickness=1)
        card.pack(fill="x")
        state_row = tk.Frame(card, bg="white")
        state_row.pack(fill="x")
        self.dot = tk.Canvas(state_row, width=14, height=14, bg="white", highlightthickness=0)
        self.dot.pack(side="left", padx=(0, 8))
        self.indicator = self.dot.create_oval(2, 2, 12, 12, fill="#87958d", outline="")
        self.status_label = tk.Label(state_row, font=("Microsoft YaHei UI", 12, "bold"), bg="white", fg="#263a30")
        self.status_label.pack(side="left")
        self.description_label = tk.Label(card, font=("Microsoft YaHei UI", 9), bg="white", fg="#718078", anchor="w")
        self.description_label.pack(fill="x", pady=(6, 15))

        address_row = tk.Frame(card, bg="#f4f8f5", padx=12, pady=10)
        address_row.pack(fill="x")
        tk.Label(address_row, text="访问地址", font=("Microsoft YaHei UI", 9),
                 fg="#7a8c81", bg="#f4f8f5").pack(side="left", padx=(0, 18))
        tk.Label(address_row, text=ADDRESS, font=("Consolas", 10),
                 fg="#285d4a", bg="#f4f8f5").pack(side="left")

        actions = tk.Frame(outer, bg="#f3f6f4")
        actions.pack(fill="x", pady=(17, 20))
        self.open_button = tk.Button(actions, text="打开知识库", command=self.open_browser,
                                     font=("Microsoft YaHei UI", 10, "bold"), fg="white", bg="#236b55",
                                     activeforeground="white", activebackground="#195541", disabledforeground="#b5c8bd",
                                     relief="flat", bd=0, padx=20, pady=9, cursor="hand2")
        self.open_button.pack(side="left", padx=(0, 10))
        self.toggle_button = tk.Button(actions, command=self.toggle, font=("Microsoft YaHei UI", 10),
                                       fg="#315948", bg="white", activebackground="#eaf2ed",
                                       disabledforeground="#a8b5ad", relief="flat", bd=0, padx=20, pady=9, cursor="hand2")
        self.toggle_button.pack(side="left")

        logs_header = tk.Frame(outer, bg="#f3f6f4")
        logs_header.pack(fill="x", pady=(0, 8))
        tk.Label(logs_header, text="运行记录", font=("Microsoft YaHei UI", 10, "bold"),
                 fg="#34483d", bg="#f3f6f4").pack(side="left")
        tk.Label(logs_header, text="服务启动和异常信息", font=("Microsoft YaHei UI", 9),
                 fg="#95a39a", bg="#f3f6f4").pack(side="right")
        log_frame = tk.Frame(outer, bg="white", highlightbackground="#e0e9e3", highlightthickness=1)
        log_frame.pack(fill="both", expand=True)
        scrollbar = tk.Scrollbar(log_frame)
        scrollbar.pack(side="right", fill="y")
        self.log_text = tk.Text(log_frame, height=7, wrap="word", font=("Microsoft YaHei UI", 9),
                                fg="#53665a", bg="white", relief="flat", padx=12, pady=10,
                                yscrollcommand=scrollbar.set, state="disabled")
        self.log_text.pack(fill="both", expand=True)
        scrollbar.config(command=self.log_text.yview)
        self._render("stopped", "服务未启动", "点击启动服务，或重新打开此启动器。", "#87958d")

    def _render(self, state, title, description, color):
        self.state = state
        self.status_label.config(text=title)
        self.description_label.config(text=description)
        self.dot.itemconfig(self.indicator, fill=color)
        self.open_button.config(state="normal" if state in {"running", "external"} else "disabled")
        if state in {"running", "external", "stopping"}:
            self.toggle_button.config(text="停止服务", state="normal" if state == "running" else "disabled")
        else:
            self.toggle_button.config(text="启动服务", state="normal" if state in {"stopped", "failed"} else "disabled")

    def _log(self, message):
        message = message.rstrip()
        if not message:
            return
        self.log_text.config(state="normal")
        self.log_text.insert("end", message + "\n")
        if int(self.log_text.index("end-1c").split(".")[0]) > 500:
            self.log_text.delete("1.0", "101.0")
        self.log_text.see("end")
        self.log_text.config(state="disabled")

    def start(self):
        if self.state not in {"stopped", "failed"} or self.closing:
            return
        self.stop_requested.clear()
        self.process = None
        self._render("starting", "正在启动", "正在检查并启动知识库服务，请稍候。", "#cb9d46")
        self._log("正在检查本地服务……")
        self.worker = threading.Thread(target=self._run, daemon=True)
        self.worker.start()

    def _run(self):
        error = None
        try:
            port_state = inspect_port()
            if self.stop_requested.is_set():
                return
            if port_state == "running":
                self.events.put(("external", ""))
                return
            if port_state == "occupied":
                error = "8000 端口已被其他程序占用，请关闭占用程序后重新启动。"
                return

            executable = PROJECT_DIR / ".venv" / "Scripts" / "python.exe"
            self.process = subprocess.Popen(
                [str(executable), "-X", "utf8", "-u", str(PROJECT_DIR / "launcher.py"), "--serve"],
                cwd=PROJECT_DIR, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, encoding="utf-8", errors="replace", bufsize=1,
                creationflags=subprocess.CREATE_NO_WINDOW,
            )
            if self.stop_requested.is_set():
                self._signal_stop()
            for line in self.process.stdout:
                if line.strip() == READY_MESSAGE:
                    self.events.put(("ready", ""))
                else:
                    self.events.put(("log", line))
            code = self.process.wait()
            if not self.stop_requested.is_set():
                error = f"服务已退出（代码 {code}），请查看运行记录。"
        except Exception as exc:  # noqa: BLE001
            error = f"启动服务失败：{exc}"
        finally:
            self.events.put(("finished", error))

    def _signal_stop(self):
        process = self.process
        if process is not None and process.poll() is None:
            try:
                process.stdin.write("\n")
                process.stdin.flush()
            except (BrokenPipeError, OSError, ValueError):
                pass

    def stop(self):
        self.stop_requested.set()
        self._render("stopping", "正在停止", "正在等待服务完成当前操作，请稍候。", "#cb9d46")
        self._log("正在停止知识库服务……")
        self._signal_stop()

    def toggle(self):
        if self.state == "running":
            self.stop()
        elif self.state in {"stopped", "failed"}:
            self.start()

    def open_browser(self):
        try:
            opened = webbrowser.open(ADDRESS, new=2)
        except OSError as exc:
            self._log(f"无法打开浏览器：{exc}")
            return
        if not opened:
            self._log(f"无法打开浏览器，请手动访问 {ADDRESS}")

    def _poll_events(self):
        while True:
            try:
                kind, value = self.events.get_nowait()
            except queue.Empty:
                break
            if kind == "log":
                self._log(value)
            elif kind == "ready" and not self.stop_requested.is_set() and not self.closing:
                self._render("running", "服务运行中", "知识库已就绪。关闭启动器时会停止本服务。", "#2e9d6e")
                self._log("知识库已就绪，正在打开浏览器。")
                self.open_browser()
            elif kind == "external" and not self.closing:
                self._render("external", "服务已在运行", "该服务由其他程序启动，请在原程序中停止。", "#2e9d6e")
                self._log("检测到正在运行的知识库，正在打开浏览器。")
                self.open_browser()
            elif kind == "finished":
                if self.closing:
                    self.window.destroy()
                    return
                if self.state == "external":
                    continue
                if value:
                    self._log(value)
                    self._render("failed", "启动失败", value, "#c76054")
                else:
                    self._render("stopped", "服务已停止", "点击启动服务即可重新打开知识库。", "#87958d")
                    self._log("服务已停止。")
        self.window.after(100, self._poll_events)

    def close(self):
        self.closing = True
        if self.worker is not None and self.worker.is_alive():
            self.stop()
        else:
            self.window.destroy()


if __name__ == "__main__":
    os.chdir(PROJECT_DIR)
    if sys.argv[1:] == ["--serve"]:
        serve()
    else:
        root = tk.Tk()
        Launcher(root)
        root.mainloop()
