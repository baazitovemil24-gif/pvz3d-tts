# Piper TTS (Ирина, женский русский) для произвольных ответов агента ПВЗ
# на Render free (512 МБ RAM). Silero+torch не влез в Amvera Trial,
# поэтому здесь лёгкий ONNX: модель ru_RU-irina-medium ~61 МБ, без torch.
# Голос НЕ Светлана и не Silero xenia: это Piper Ирина (данные RHVoice),
# женский русский. denis/dmitri/ruslan — мужские, поэтому взята irina.
# Модель скачивается при сборке Render (buildCommand) в ./model и лежит
# в образе, поэтому холодный старт не ждёт загрузку 61 МБ.
import os
# Один поток — меньше RAM и предсказуемее на слабом Trial CPU.
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import io, json, re, threading, time, urllib.request, wave
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs

VOICE_NAME = "piper-irina"
MODEL_FILE = "ru_RU-irina-medium.onnx"
MODEL_BASE = ("https://huggingface.co/rhasspy/piper-voices/resolve/main/"
              "ru/ru_RU/irina/medium/")
MAX_CHARS = 600

_voice = None
_lock = threading.Lock()


def model_dir():
    d = os.environ.get("PIPER_MODEL_DIR")
    if not d:
        d = os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "model")
    os.makedirs(d, exist_ok=True)
    return d


def download(url, path, min_size):
    if os.path.isfile(path) and os.path.getsize(path) >= min_size:
        return
    tmp = path + ".part"
    print("downloading", url, flush=True)
    req = urllib.request.Request(url, headers={"User-Agent": "pvz3d-tts"})
    with urllib.request.urlopen(req, timeout=300) as r, open(tmp, "wb") as f:
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
    if os.path.getsize(tmp) < min_size:
        os.remove(tmp)
        raise RuntimeError("скачанный файл слишком мал: " + url)
    os.replace(tmp, path)


def get_voice():
    global _voice
    if _voice is None:
        d = model_dir()
        model = os.path.join(d, MODEL_FILE)
        download(MODEL_BASE + MODEL_FILE, model, 50_000_000)
        download(MODEL_BASE + MODEL_FILE + ".json", model + ".json", 1000)
        try:
            from piper_tts import PiperVoice
            from piper_tts.config import PiperConfig
            import onnxruntime
            # Низкий расход RAM для Trial: без CPU memory arena и mem pattern
            # onnxruntime не копит кэш под каждый размер фразы.
            opts = onnxruntime.SessionOptions()
            opts.intra_op_num_threads = 1
            opts.inter_op_num_threads = 1
            opts.enable_cpu_mem_arena = False
            opts.enable_mem_pattern = False
            with open(model + ".json", encoding="utf-8") as f:
                config = PiperConfig.from_dict(json.load(f))
            _voice = PiperVoice(
                config=config,
                session=onnxruntime.InferenceSession(
                    model, sess_options=opts,
                    providers=["CPUExecutionProvider"]))
        except Exception as e:
            print("low-mem load failed, fallback:", e, flush=True)
            try:
                from piper_tts import PiperVoice
            except ImportError:  # старые версии пакета
                from piper import PiperVoice
            _voice = PiperVoice.load(model)
        print("piper voice loaded", flush=True)
    return _voice


# Piper/espeak читает цифры плохо — разворачиваем частые случаи в слова.
NUM_WORDS = {
    "0": "ноль", "1": "один", "2": "два", "3": "три", "4": "четыре",
    "5": "пять", "6": "шесть", "7": "семь", "8": "восемь", "9": "девять",
    "10": "десять", "11": "одиннадцать", "12": "двенадцать",
    "13": "тринадцать", "14": "четырнадцать", "15": "пятнадцать",
    "16": "шестнадцать", "17": "семнадцать", "18": "восемнадцать",
    "19": "девятнадцать", "20": "двадцать", "30": "тридцать",
    "40": "сорок", "50": "пятьдесят", "60": "шестьдесят",
    "70": "семьдесят", "80": "восемьдесят", "90": "девяносто",
    "100": "сто", "200": "двести", "300": "триста", "400": "четыреста",
    "500": "пятьсот", "600": "шестьсот", "700": "семьсот",
    "800": "восемьсот", "900": "девятьсот",
}


def num_to_words(n):
    if n in NUM_WORDS:
        return NUM_WORDS[n]
    if len(n) == 2:
        return NUM_WORDS[n[0] + "0"] + " " + NUM_WORDS[n[1]]
    if len(n) == 3:
        rest = n[1:].lstrip("0")
        return NUM_WORDS[n[0] + "00"] + (" " + num_to_words(rest) if rest else "")
    return " ".join(NUM_WORDS[d] for d in n)


def clean_text(text):
    text = "".join(ch if ord(ch) >= 32 else " " for ch in str(text))
    text = text.replace("WB", "ВБ").replace("wb", "ВБ")
    text = text.replace("OZON", "Озон").replace("Ozon", "Озон").replace("ozon", "Озон")
    text = re.sub(r"\d+", lambda m: num_to_words(m.group(0)), text)
    text = re.sub(r"[A-Za-z]+", " ", text)
    text = re.sub(r"[^А-Яа-яЁё0-9\s\.,!\?:;\-—+()«»\"]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()[:MAX_CHARS]
    if text and text[-1] not in ".!?":
        text += "."
    return text


def split_chunks(text, limit=80):
    # Короткие куски = меньше пиковая RAM на длинных ответах.
    parts = re.split(r"(?<=[.!?])\s+", text)
    chunks = []
    for part in parts:
        while len(part) > limit:
            cut = max(part.rfind(sep, 0, limit) for sep in (", ", "; ", " "))
            if cut <= 0:
                cut = limit
            chunks.append(part[:cut].strip())
            part = part[cut:].strip(" ,;")
        if part.strip():
            chunks.append(part.strip())
    return chunks or [text]


def synth_wav(text):
    voice = get_voice()
    frames = []
    params = None
    # Модель не потокобезопасна — синтез строго по одному.
    with _lock:
        for chunk in split_chunks(text):
            buf = io.BytesIO()
            with wave.open(buf, "wb") as w:
                voice.synthesize_wav(chunk, w)
            buf.seek(0)
            with wave.open(buf, "rb") as r:
                params = (r.getnchannels(), r.getsampwidth(), r.getframerate())
                frames.append(r.readframes(r.getnframes()))
    out = io.BytesIO()
    with wave.open(out, "wb") as w:
        w.setnchannels(params[0])
        w.setsampwidth(params[1])
        w.setframerate(params[2])
        for fr in frames:
            w.writeframes(fr)
    return out.getvalue()


class H(BaseHTTPRequestHandler):
    def _cors(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "POST,GET,OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.send_header("Access-Control-Expose-Headers", "X-Voice")

    def _json(self, code, obj):
        body = json.dumps(obj, ensure_ascii=False).encode()
        self.send_response(code)
        self._cors()
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_OPTIONS(self):
        self.send_response(204)
        self._cors()
        self.end_headers()

    def _handle(self, text):
        text = clean_text(text or "")
        if not text:
            self._json(400, {"error": "Нужен text"})
            return
        t0 = time.time()
        try:
            wav = synth_wav(text)
        except Exception as e:
            self._json(502, {"error": "piper: " + str(e)})
            return
        if len(wav) < 1000:
            self._json(502, {"error": "piper: пустой звук"})
            return
        self.send_response(200)
        self._cors()
        self.send_header("Content-Type", "audio/wav")
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Voice", VOICE_NAME)
        self.send_header("X-Synth-Ms", str(int((time.time() - t0) * 1000)))
        self.send_header("Content-Length", str(len(wav)))
        self.end_headers()
        self.wfile.write(wav)

    def do_POST(self):
        n = int(self.headers.get("Content-Length") or 0)
        try:
            data = json.loads(self.rfile.read(n).decode("utf-8") or "{}")
        except Exception:
            data = {}
        self._handle(data.get("text", ""))

    def do_GET(self):
        qs = parse_qs(urlparse(self.path).query)
        if "text" in qs:
            self._handle(qs["text"][0])
        else:
            self._json(200, {"ok": True, "voice": VOICE_NAME,
                             "model": MODEL_FILE, "sample_rate": 22050})

    def log_message(self, *a):
        pass


if __name__ == "__main__":
    # Прогрев: скачать модель и синтезировать фразу при старте,
    # чтобы первый ответ не ждал загрузку и сразу было видно OOM.
    try:
        synth_wav("Слушаю.")
        print("piper warmup ok", flush=True)
    except Exception as e:
        print("piper warmup failed:", e, flush=True)
    port = int(os.environ.get("PORT", "8000"))
    print("listening on", port, flush=True)
    ThreadingHTTPServer(("0.0.0.0", port), H).serve_forever()
