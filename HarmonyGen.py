import json
import math
import struct
import sys
import threading
import time
import wave
from colorama import just_fix_windows_console

just_fix_windows_console()

try:
    import numpy as np
except ImportError:
    np = None

try:
    import sounddevice as sd
except (ImportError, OSError):
    sd = None

try:
    import soundfile as sf
except (ImportError, OSError):
    sf = None

try:
    from scipy.signal import resample_poly
except ImportError:
    resample_poly = None

try:
    import matplotlib
    _backend = matplotlib.get_backend().lower()
    if _backend in ("agg", "cairo", "pdf", "ps", "svg", "template"):
        try:
            matplotlib.use("TkAgg")
        except (ValueError, ImportError):
            pass
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation
    from matplotlib.patches import Rectangle
except ImportError:
    plt = None
    FuncAnimation = None
    Rectangle = None

HAS_SOUND = np is not None and sd is not None
HAS_SF = np is not None and sf is not None
HAS_SCI = np is not None and resample_poly is not None
HAS_PLOT = np is not None and plt is not None

REQUIRED = ("count", "phase", "amplitude", "rate", "freq", "offset")
DEFAULT_PLAY_RATE = 48000
MAX_BUFFER_SECONDS = 60
SCENARIOS_FILE = "scenarios.json"

LABELS = {
    "count": "count: Количество отсчётов",
    "phase": "phase: Начальная фаза (°)",
    "amplitude": "amplitude: Амплитуда",
    "rate": "rate: Частота дискретизации (Гц)",
    "freq": "freq: Частота сигнала (Гц)",
    "offset": "offset: Смещение сигнала",
}

MODES = {"w", "a"}
FORMATS = {"raw", "conv"}

COLOR = sys.stdout.isatty()


def harmgen(count, phase, amplitude, rate, freq, offset):
    if rate <= 0:
        raise ValueError("rate must be positive")
    if count < 0:
        raise ValueError("count must be non-negative")
    if not math.isfinite(phase):
        raise ValueError("phase must be finite")
    if not math.isfinite(amplitude):
        raise ValueError("amplitude must be finite")
    if not math.isfinite(freq) or not 0 <= freq < rate / 2:
        raise ValueError("frequency exceeds Nyquist limit")
    if not math.isfinite(offset):
        raise ValueError("offset must be finite")

    if isinstance(freq, int):
        freq_num, freq_den = freq, 1
    else:
        freq_num, freq_den = freq.as_integer_ratio()

    phase_rad = math.radians(math.remainder(phase, 360))
    cycle_den = rate * freq_den

    return [
        amplitude * math.sin(
            math.tau * ((freq_num * t) % cycle_den) / cycle_den + phase_rad
        ) + offset
        for t in range(count)
    ]


def convsignal(signal):
    return [round(value) for value in signal]


def save_signal(path, signal, mode="w", fmt="raw"):
    if mode not in MODES:
        raise ValueError("Режим должен быть w или a")
    if fmt not in FORMATS:
        raise ValueError("Формат должен быть raw или conv")

    if fmt == "conv":
        signal = convsignal(signal)

    with open(path, mode, encoding="utf-8") as file:
        file.write("\n".join(map(str, signal)) + "\n")

    return signal


def read_signal_file(path):
    values = []
    with open(path, "r", encoding="utf-8") as file:
        for line in file:
            line = line.strip()
            if line:
                values.append(float(line))

    if not values:
        raise ValueError(f"Файл пуст или не содержит чисел: {path}")

    scale = 32768.0 if max(abs(v) for v in values) > 1.5 else 1.0
    return values, scale


def read_wav_samples(path):
    with wave.open(path, "rb") as wav:
        channels = wav.getnchannels()
        width = wav.getsampwidth()
        framerate = wav.getframerate()
        nframes = wav.getnframes()
        raw = wav.readframes(nframes)

    if width == 1:
        samples = [b - 128 for b in raw]
        max_value = 128.0
    elif width in (2, 4):
        code = {2: "h", 4: "i"}[width]
        samples = list(struct.unpack(f"<{len(raw) // width}{code}", raw))
        max_value = float(1 << (width * 8 - 1))
    elif width == 3:
        samples = [
            int.from_bytes(raw[i:i + 3], "little", signed=True)
            for i in range(0, len(raw), 3)
        ]
        max_value = 8388608.0
    else:
        raise ValueError(f"Неподдерживаемая разрядность: {width * 8} бит")

    if channels > 1:
        samples = [
            sum(samples[i:i + channels]) / channels
            for i in range(0, len(samples), channels)
        ]

    return samples, max_value, framerate


def read_audio_soundfile(path):
    if not HAS_SF:
        raise ValueError(
            "Для MP3/других форматов установите: pip install soundfile"
        )

    try:
        data, framerate = sf.read(path, dtype="float64", always_2d=True)
    except Exception as exc:
        raise ValueError(f"Не удалось прочитать {path}: {exc}")

    if data.shape[0] == 0:
        raise ValueError(f"Файл не содержит отсчётов: {path}")

    if data.shape[1] > 1:
        data = data.mean(axis=1)
    else:
        data = data[:, 0]

    samples = np.round(data * 32767).astype(np.int32).tolist()
    return samples, 32768.0, int(framerate)


def load_audio(path):
    ext = path.rsplit(".", 1)[-1].lower() if "." in path else ""
    if ext == "wav":
        return read_wav_samples(path)
    return read_audio_soundfile(path)


def resample_samples(samples, src_rate, dst_rate):
    src_rate, dst_rate = int(src_rate), int(dst_rate)
    if not samples or src_rate == dst_rate:
        return samples, dst_rate

    if HAS_SCI:
        g = math.gcd(src_rate, dst_rate)
        up, down = dst_rate // g, src_rate // g
        return resample_poly(samples, up, down).tolist(), dst_rate

    if np is None:
        raise ValueError("Для ресемплинга установите: pip install scipy numpy")

    ratio = dst_rate / src_rate
    n_out = max(1, int(round(len(samples) * ratio)))
    x_src = np.arange(len(samples))
    x_dst = np.linspace(0, len(samples) - 1, n_out)
    return np.interp(x_dst, x_src, samples).tolist(), dst_rate


def audio_to_signal(input_path, output_path, mode, output_format,
                    target_rate=None, rate_source=""):
    try:
        samples, max_value, framerate = load_audio(input_path)
        original_rate = framerate

        if target_rate is not None and int(target_rate) != int(framerate):
            if int(target_rate) <= 0:
                raise ValueError("RATE должен быть > 0")
            samples, framerate = resample_samples(samples, framerate, target_rate)

        signal = (
            [sample / max_value for sample in samples]
            if output_format == "raw"
            else samples
        )
        save_signal(output_path, signal, mode, output_format)

        ext = input_path.rsplit(".", 1)[-1].upper() if "." in input_path else "?"
        success(f"Сигнал сохранён: {output_path}")
        info(f"Исходный файл: {input_path} ({ext})")
        info(f"Частота исходника: {original_rate} Гц")

        if target_rate is not None and int(target_rate) != original_rate:
            src = f" ({rate_source})" if rate_source else ""
            info(f"Ресемплинг: {original_rate} → {framerate} Гц{src}")
        elif target_rate is not None:
            info("Ресемплинг не требуется: частоты совпадают")
        elif original_rate != DEFAULT_PLAY_RATE:
            info(f"Совет: укажите RATE или задайте rate в settings "
                 f"(текущий {original_rate} Гц отличается от {DEFAULT_PLAY_RATE})")

        info(f"Частота дискретизации: {framerate} Гц")
        info(f"Количество отсчётов: {len(signal)}")
        info(f"Длительность: {len(signal) / framerate * 1000:.3f} ms")
        info(f"Формат: {output_format.upper()}")

    except (wave.Error, OSError, ValueError, struct.error) as exc:
        error(str(exc))


def plot_signal(values, rate, title="Signal", segments=None):
    if not HAS_PLOT:
        error("Установите: pip install matplotlib numpy")
        return False
    if not values:
        error("Пустой сигнал")
        return False

    rate = int(rate)
    if rate <= 0:
        error("rate должен быть > 0")
        return False

    try:
        t = np.arange(len(values)) / rate
        fig, ax = plt.subplots(figsize=(12, 4))

        if segments:
            cmap = plt.cm.tab10 if len(segments) <= 10 else plt.cm.tab20
            ncolors = 10 if len(segments) <= 10 else 20
            for i, (start, end, label) in enumerate(segments):
                ax.plot(t[start:end], values[start:end],
                        color=cmap(i % ncolors), label=label, linewidth=0.9)
                if start > 0:
                    ax.axvline(t[start], color="gray",
                               linestyle="--", alpha=0.5, linewidth=0.7)
        else:
            ax.plot(t, values, color="C0", linewidth=0.9)

        ax.set_xlabel("Время (с)")
        ax.set_ylabel("Амплитуда")
        ax.set_title(title)
        ax.grid(True, alpha=0.3)

        if segments:
            ncol = 1 if len(segments) <= 6 else 2
            ax.legend(loc="upper right", fontsize=7, ncol=ncol)

        plt.tight_layout()
        try:
            plt.show(block=True)
        except KeyboardInterrupt:
            pass
        finally:
            plt.close(fig)
        return True
    except Exception as exc:
        error(f"Ошибка графика: {exc}")
        return False


def play_array(values, scale, rate):
    if not HAS_SOUND:
        error("Установите: pip install sounddevice numpy")
        return False
    if not values:
        error("Пустой сигнал")
        return False

    rate = int(rate)
    if rate <= 0:
        error("rate должен быть > 0")
        return False

    try:
        audio = (np.asarray(values, dtype=np.float32) / scale).clip(-1.0, 1.0)
        info(f"Воспроизведение {len(values)} отсчётов @ {rate} Гц "
             f"({len(values) / rate * 1000:.1f} ms)...")
        sd.play(audio, rate, latency="high")
        sd.wait()
        success("Готово")
        return True
    except KeyboardInterrupt:
        sd.stop()
        info("Остановлено")
        return False
    except Exception as exc:
        error(f"Ошибка воспроизведения: {exc}")
        return False


def play_with_plot(values, scale, rate, title="Signal", segments=None):
    if not values:
        error("Пустой сигнал")
        return False

    rate = int(rate)
    if rate <= 0:
        error("rate должен быть > 0")
        return False

    if not HAS_SOUND:
        if HAS_PLOT:
            info("Аудио недоступно, показываю только график")
            return plot_signal(values, rate, title, segments)
        error("Установите: pip install sounddevice numpy matplotlib")
        return False

    if not HAS_PLOT:
        return play_array(values, scale, rate)

    try:
        audio = (np.asarray(values, dtype=np.float32) / scale).clip(-1.0, 1.0)
    except Exception as exc:
        error(f"Ошибка подготовки аудио: {exc}")
        return False

    n = len(values)
    duration = n / rate
    t = np.arange(n) / rate

    try:
        fig, ax = plt.subplots(figsize=(12, 4))

        if segments:
            cmap = plt.cm.tab10 if len(segments) <= 10 else plt.cm.tab20
            ncolors = 10 if len(segments) <= 10 else 20
            for i, (start, end, label) in enumerate(segments):
                ax.plot(t[start:end], values[start:end],
                        color=cmap(i % ncolors), label=label, linewidth=0.9)
                if start > 0:
                    ax.axvline(t[start], color="gray",
                               linestyle="--", alpha=0.5, linewidth=0.7)
        else:
            ax.plot(t, values, color="C0", linewidth=0.9)

        ax.set_xlabel("Время (с)")
        ax.set_ylabel("Амплитуда")
        ax.set_title(title)
        ax.grid(True, alpha=0.3)
        ax.set_xlim(0, duration if duration > 0 else 1)

        if segments:
            ncol = 1 if len(segments) <= 6 else 2
            ax.legend(loc="upper right", fontsize=7, ncol=ncol)

        ax.relim()
        ax.autoscale_view(scalex=False, scaley=True)
        ymin, ymax = ax.get_ylim()
        ypad = (ymax - ymin) * 0.05 or 1.0
        ax.set_ylim(ymin - ypad, ymax + ypad)
        y_lo, y_hi = ax.get_ylim()

        fig.canvas.draw()

        played_rect = Rectangle(
            (0, y_lo), 0, y_hi - y_lo,
            facecolor="red", alpha=0.12, edgecolor="none", zorder=3,
        )
        ax.add_patch(played_rect)
        playhead = ax.axvline(0, color="red", linewidth=1.5, zorder=10)
        time_text = ax.text(
            0.02, 0.97, "", transform=ax.transAxes,
            fontsize=9, va="top",
            bbox=dict(boxstyle="round,pad=0.3",
                      facecolor="white", alpha=0.85),
            zorder=11,
        )

        position = [0]
        state = {
            "stream_started": False,
            "playback_started": False,
            "t0": 0.0,
        }

        def callback(outdata, frames, time_info, status):
            if not state["playback_started"]:
                state["playback_started"] = True
                state["t0"] = time.monotonic()

            end = position[0] + frames
            if end <= n:
                outdata[:, 0] = audio[position[0]:end]
                position[0] = end
            else:
                rem = n - position[0]
                if rem > 0:
                    outdata[:rem, 0] = audio[position[0]:n]
                    outdata[rem:, 0] = 0
                else:
                    outdata[:, 0] = 0
                position[0] = n

        stream = sd.OutputStream(
            samplerate=rate,
            channels=1,
            dtype="float32",
            callback=callback,
            blocksize=0,
            latency="high", 
        )

        def update(frame):
            if not state["stream_started"]:
                state["stream_started"] = True
                try:
                    stream.start()
                except Exception as exc:
                    error(f"Не удалось запустить аудио: {exc}")

            if not state["playback_started"]:
                return playhead, played_rect, time_text

            elapsed = time.monotonic() - state["t0"]
            if elapsed > duration:
                elapsed = duration
            playhead.set_xdata((elapsed, elapsed))
            played_rect.set_width(elapsed)
            time_text.set_text(f"{elapsed:.2f} / {duration:.2f} с")
            return playhead, played_rect, time_text

        anim = FuncAnimation(
            fig, update, interval=50, blit=True, cache_frame_data=False,
        )
        _ = anim

        info(f"Воспроизведение @ {rate} Гц. Закройте окно для остановки.")

        try:
            plt.show(block=True)
        except KeyboardInterrupt:
            pass
        finally:
            try:
                stream.close()
            except Exception:
                pass
            plt.close(fig)

        return True

    except Exception as exc:
        error(f"Ошибка графика: {exc}")
        return False


def play_stream(settings, block=4096):
    if not HAS_SOUND:
        error("Установите: pip install sounddevice numpy")
        return False

    rate = int(settings["rate"])
    total = int(settings["count"])
    if total <= 0:
        error("count должен быть > 0")
        return False

    local = dict(settings)
    played = 0

    info(f"Потоковое воспроизведение {total} отсчётов @ {rate} Гц...")
    try:
        with sd.OutputStream(samplerate=rate, channels=1,
                             dtype="float32", latency="high") as stream:
            while played < total:
                n = min(block, total - played)
                chunk = harmgen(
                    count=n,
                    phase=local["phase"],
                    amplitude=local["amplitude"],
                    rate=rate,
                    freq=local["freq"],
                    offset=local["offset"],
                )
                local["phase"] = math.degrees(math.remainder(
                    math.radians(local["phase"])
                    + math.tau * local["freq"] * n / rate,
                    math.tau,
                ))
                audio = (np.asarray(chunk, dtype=np.float32) / 32768.0).clip(-1.0, 1.0)
                stream.write(audio.reshape(-1, 1))
                played += n

        success("Готово")
        return True
    except KeyboardInterrupt:
        info("Остановлено")
        return False
    except Exception as exc:
        error(f"Ошибка воспроизведения: {exc}")
        return False


def build_with_segments(construction, sum_signals=False):
    signal = []
    segments = []
    phase = construction[0]["phase"]
    rate = int(construction[0]["rate"])

    if sum_signals and any(int(seg["rate"]) != rate for seg in construction):
        raise ValueError("Для суммирования у всех участков должна совпадать rate")

    for i, seg in enumerate(construction, 1):
        start = 0 if sum_signals else len(signal)
        part = harmgen(
            count=seg["count"],
            phase=seg["phase"] if sum_signals else phase,
            amplitude=seg["amplitude"],
            rate=seg["rate"],
            freq=seg["freq"],
            offset=seg["offset"],
        )
        if sum_signals:
            if len(part) > len(signal):
                signal.extend([0.0] * (len(part) - len(signal)))
            for sample_index, value in enumerate(part):
                signal[sample_index] += value
        else:
            signal.extend(part)
        segments.append((start, start + len(part),
                         f"#{i} N={seg['count']} F={seg['freq']}Hz"))

        if not sum_signals:
            phase = math.degrees(math.remainder(
                math.radians(phase)
                + math.tau * seg["freq"] * seg["count"] / seg["rate"],
                math.tau,
            ))

    return signal, segments, rate


def graph_construction(construction, sum_signals=False):
    if not construction:
        error("Нет участков")
        return False
    signal, segments, rate = build_with_segments(construction, sum_signals)
    return plot_signal(signal, rate,
                       title=f"{'Сумма' if sum_signals else 'Конструкция'} "
                             f"({len(construction)} участков)",
                       segments=segments)


def play_construction(construction, sum_signals=False):
    if not construction:
        error("Нет участков")
        return False
    signal, segments, rate = build_with_segments(construction, sum_signals)
    return play_with_plot(
        signal, 32768.0, rate,
        title=f"{'Сумма' if sum_signals else 'Конструкция'} "
              f"({len(construction)} участков)",
        segments=segments,
    )


def parse_number(value):
    try:
        return int(value)
    except ValueError:
        return float(value)


def parse_setting(key, value):
    number = int(value) if key in ("count", "rate") else parse_number(value)
    if key == "count" and number < 0:
        raise ValueError("count must be non-negative")
    if key == "rate" and number <= 0:
        raise ValueError("rate must be positive")
    if not math.isfinite(number):
        raise ValueError(f"{key} must be finite")
    return number


def require_settings(settings):
    missing = [key for key in REQUIRED if settings.get(key) is None]
    if missing:
        raise ValueError("Не заданы параметры: " + ", ".join(missing))


def resolve_play_rate(explicit, settings):
    if explicit is not None:
        return explicit, "аргумент"
    if settings.get("rate"):
        return int(settings["rate"]), "settings"
    return DEFAULT_PLAY_RATE, "по умолчанию"


def style(text, code):
    return f"\033[{code}m{text}\033[0m" if COLOR else text


def clear_screen():
    print("\033[2J\033[H", end="")


def header(title):
    print()
    print(style("╭" + "─" * 48 + "╮", "36"))
    print(style("│" + title.center(48) + "│", "1;36"))
    print(style("╰" + "─" * 48 + "╯", "36"))


def draw_screen(title, content=()):
    clear_screen()
    header(title)
    for line in content:
        print(line)


def success(message):
    print(f"{style('[OK]', '32')} {message}")


def error(message):
    print(f"{style('[ERROR]', '31')} {message}")


def info(message):
    print(f"{style('[INFO]', '36')} {message}")


def read_command(prompt):
    try:
        return input(style(f"{prompt} >>> ", "1;36")).strip().split()
    except EOFError:
        return ["quit"]


def cmd_play_file(path, explicit_rate, settings):
    rate, src = resolve_play_rate(explicit_rate, settings)
    info(f"rate = {rate} ({src})")

    try:
        values, scale = read_signal_file(path)
    except (OSError, ValueError) as exc:
        error(str(exc))
        return False

    fmt = "conv" if scale != 1.0 else "raw"
    duration = len(values) / rate
    info(f"Файл: {path} ({fmt}), {len(values)} отсчётов, {duration:.2f} с")

    if duration > MAX_BUFFER_SECONDS:
        info(f"Файл длиннее {MAX_BUFFER_SECONDS} с — без графика")
        return play_array(values, scale, rate)

    return play_with_plot(values, scale, rate, title=f"{path} ({fmt})")


def cmd_graph_file(path, explicit_rate, settings):
    rate, src = resolve_play_rate(explicit_rate, settings)

    try:
        values, scale = read_signal_file(path)
    except (OSError, ValueError) as exc:
        error(str(exc))
        return False

    fmt = "conv" if scale != 1.0 else "raw"
    info(f"{path} ({fmt}), {len(values)} отсчётов")
    info(f"rate = {rate} ({src})")
    return plot_signal(values, rate, title=f"{path} ({fmt}) @ {rate} Гц")


def show_settings(settings):
    content = [
        f"  {LABELS[name]:<34} "
        f"{'Не задано' if value is None else value}"
        for name, value in settings.items()
    ]
    draw_screen("CURRENT SETTINGS", content)


def settings_menu(settings):
    while True:
        show_settings(settings)
        info("Введите параметр и значение")
        info("Команды: show | reset | back")

        com = read_command("settings")
        if not com:
            continue

        action = com[0].lower()

        if action in ("back", "menu", "0"):
            return
        elif action == "show":
            continue
        elif action == "reset":
            settings.update({key: None for key in settings})
            success("Настройки сброшены")
        elif action in settings:
            if len(com) != 2:
                error(f"Использование: {action} <value>")
                continue
            try:
                settings[action] = parse_setting(action, com[1])
                success(f"{action} = {settings[action]}")
            except ValueError:
                error("Некорректное значение")
        else:
            error("Неизвестный параметр")


def generate_file(settings, filename, mode, output_format):
    try:
        require_settings(settings)
        signal = harmgen(**settings)
        save_signal(filename, signal, mode, output_format)

        success(f"Сигнал сохранён: {filename}")
        info(f"Количество отсчётов: {len(signal)}")
        info(f"Формат: {output_format.upper()}")
        info(f"Длительность: {settings['count'] / settings['rate'] * 1000:.3f} ms")
    except (ValueError, OSError, OverflowError) as exc:
        error(str(exc))


def show_help():
    content = [
        style("MAIN MENU", "1;33"),
        "  settings                  Открыть настройки",
        "  generate FILE w|a FORMAT  Создать сигнал",
        "  play                      Прослушать сигнал по настройкам",
        "  play FILE [RATE]          Прослушать файл (с бегущим плейхедом)",
        "  graph FILE [RATE]         Показать график файла сигнала",
        "  construct                 Конструктор сигналов",
        "  scenarios                 Управление сценариями параметров",
        "  help                      Справка",
        "  quit                      Выход",
        "",
        style("SETTINGS", "1;33"),
        "  count 6000                Количество отсчётов",
        "  phase 45.5                Начальная фаза",
        "  amplitude 2000            Амплитуда",
        "  rate 48000                Частота дискретизации",
        "  freq 1000                 Частота сигнала",
        "  offset 2000               Смещение сигнала",
        "  reset                     Сбросить настройки",
        "  back                      Вернуться в меню",
        "",
        style("CONSTRUCTOR", "1;33"),
        "  add count=500 freq=440    Добавить участок",
        "  script bit10             Добавить участок из сценария bit10",
        "  edit 1 amplitude=1500     Изменить участок #1",
        "  list                      Список участков",
        "  remove 1                  Удалить участок",
        "  clear                     Очистить конструкцию",
        "  sum                       Суммировать участки (наложить волны)",
        "  concat                    Вернуться к последовательной сборке",
        "  graph                     Показать все участки одним графиком",
        "  graph FILE [RATE]         Показать график файла",
        "  play                      Прослушать конструкцию (с плейхедом)",
        "  play FILE [RATE]          Прослушать файл",
        "  build FILE w|a FORMAT     Собрать сигнал",
        "  back                      Выйти из конструктора",
        "",
        style("SCENARIOS", "1;33"),
        "  add bit10 count=1000 freq=10   Создать сценарий параметров",
        "  edit bit10 amplitude=2         Изменить параметры сценария",
        "  list                           Показать сценарии",
        "  remove bit10                   Удалить сценарий",
        "  В конструкторе: script bit10   Добавить участок по сценарию",
        "",
        style("AUDIO CONVERTER", "1;33"),
        "  audio IN.wav OUT.txt w|a raw|conv [RATE]   WAV → сигнал",
        "  audio IN.mp3 OUT.txt w|a raw|conv [RATE]   MP3 → сигнал",
        "  audio IN.ogg OUT.txt w|a raw|conv [RATE]   OGG/FLAC и др.",
        "  RATE не указан → берётся из settings.rate (если задан)",
        "",
        style("OUTPUT FORMATS", "1;33"),
        "  raw                       Сохранение float (-1..1)",
        "  conv                      Сохранение int (int16)",
        "",
        style("GRAPH & LIVE PLAYHEAD", "1;33"),
        "  При play поверх сигнала рисуется красная линия",
        "  Показывает, где сейчас идёт воспроизведение",
        "  Сыгранная область подкрашена, время обновляется вверху",
        "  В конструкторе участки раскрашены и разделены пунктиром",
        "  Закрытие окна останавливает воспроизведение",
        "",
        style("LOW-LATENCY PLAYBACK", "1;33"),
        "  Тяжёлый рендер сигнала выполняется ДО старта звука",
        "  Аудио стартует из первого кадра анимации",
        "  Буфер latency=\"high\" — переживает GIL-паузы matplotlib",
        "",
        style("DEPENDENCIES", "1;33"),
        "  pip install sounddevice numpy    прослушивание",
        "  pip install soundfile            MP3 и др. форматы (audio)",
        "  pip install scipy                качественный ресемплинг",
        "  pip install matplotlib           визуализация + плейхед",
        "",
        style("PLAYBACK", "1;33"),
        "  play FILE [RATE]          RATE: аргумент → settings.rate → 48000",
        f"  Сигналы длиннее {MAX_BUFFER_SECONDS} с играются без графика",
        "  Громкость: amplitude 20000 ≈ громко, 2000 ≈ тихо",
    ]
    draw_screen("COMMAND REFERENCE", content)
    input("Нажмите Enter для возврата...")


def parse_arguments(arguments):
    result = {}
    for argument in arguments:
        key, separator, value = argument.partition("=")
        if not separator or not key or not value:
            raise ValueError(f"Некорректный аргумент: {argument}")
        if key not in REQUIRED:
            raise ValueError(f"Недопустимый параметр участка: {key}")
        result[key] = parse_setting(key, value)
    return result


def load_scenarios():
    try:
        with open(SCENARIOS_FILE, "r", encoding="utf-8") as file:
            scenarios = json.load(file)
    except FileNotFoundError:
        return {}
    if not isinstance(scenarios, dict):
        raise ValueError(f"Некорректный формат файла {SCENARIOS_FILE}")

    validated = {}
    for name, parameters in scenarios.items():
        if (not isinstance(name, str) or not name.isidentifier()
                or not isinstance(parameters, dict) or not parameters):
            raise ValueError(f"Некорректный сценарий в {SCENARIOS_FILE}: {name}")
        if any(key not in REQUIRED for key in parameters):
            raise ValueError(f"Недопустимый параметр сценария {name}")
        validated[name] = {
            key: parse_setting(key, str(value))
            for key, value in parameters.items()
        }
    return validated


def save_scenarios(scenarios):
    with open(SCENARIOS_FILE, "w", encoding="utf-8") as file:
        json.dump(scenarios, file, ensure_ascii=False, indent=2)
        file.write("\n")


def scenario_menu(scenarios):
    while True:
        content = [
            "Команды: add NAME key=value [...] | edit NAME key=value [...]",
            "         list | remove NAME | back",
            "",
            "Сценарии:",
        ]
        if scenarios:
            content.extend(
                f"  {name}: " + " ".join(
                    f"{key}={value}" for key, value in parameters.items()
                )
                for name, parameters in sorted(scenarios.items())
            )
        else:
            content.append("  Список пуст")
        draw_screen("SIGNAL SCENARIOS", content)

        com = read_command("scenarios")
        if not com:
            continue
        action = com[0].lower()
        if action in ("back", "menu", "0"):
            return
        if action == "list":
            continue
        if action == "remove":
            if len(com) != 2 or com[1] not in scenarios:
                error("Использование: remove <имя существующего сценария>")
                continue
            updated = scenarios.copy()
            del updated[com[1]]
            try:
                save_scenarios(updated)
            except OSError as exc:
                error(f"Не удалось сохранить сценарии: {exc}")
                continue
            scenarios.clear()
            scenarios.update(updated)
            success(f"Сценарий {com[1]} удалён")
            continue
        if action not in ("add", "edit") or len(com) < 3:
            error("Использование: add|edit <имя> key=value [...]")
            continue

        name = com[1]
        if not name.isidentifier():
            error("Имя сценария должно быть идентификатором (например, bit10)")
            continue
        if action == "add" and name in scenarios:
            error(f"Сценарий {name} уже существует")
            continue
        if action == "edit" and name not in scenarios:
            error(f"Сценарий {name} не найден")
            continue
        try:
            parameters = scenarios.get(name, {}).copy()
            parameters.update(parse_arguments(com[2:]))
            updated = scenarios.copy()
            updated[name] = parameters
            save_scenarios(updated)
        except (ValueError, OSError) as exc:
            error(f"Не удалось обновить сценарий: {exc}")
            continue
        scenarios.clear()
        scenarios.update(updated)
        success(f"Сценарий {name} сохранён")


def construct_menu(settings, scenarios):
    construction = []
    base_settings = settings.copy()
    sum_signals = False

    while True:
        content = [
            "Команды: add | script NAME | edit | list | remove | clear | "
            "sum | concat | "
            "graph | play | build | back",
            f"Режим сборки: {'суммирование' if sum_signals else 'последовательно'}",
            "",
            "Участки:",
        ]
        if construction:
            content.extend(
                f"  #{i} | N={s['count']} F={s['freq']}Hz "
                f"A={s['amplitude']} off={s['offset']}"
                for i, s in enumerate(construction, 1)
            )
        else:
            content.append("  Список пуст")

        draw_screen("SIGNAL CONSTRUCTOR", content)

        com = read_command("construct")
        if not com:
            continue
        action = com[0].lower()

        if action in ("back", "exit"):
            return

        elif action == "add":
            try:
                segment = base_settings.copy()
                segment.update(parse_arguments(com[1:]))
                require_settings(segment)
                harmgen(**segment)
                construction.append(segment)
                success(f"Участок #{len(construction)} добавлен")
            except (TypeError, ValueError, OverflowError) as exc:
                error(str(exc))

        elif action == "script":
            if len(com) < 2:
                error("Использование: script <имя> [key=value ...]")
                continue
            name = com[1]
            if name not in scenarios:
                error(f"Сценарий {name} не найден")
                continue
            try:
                segment = base_settings.copy()
                segment.update(scenarios[name])
                segment.update(parse_arguments(com[2:]))
                require_settings(segment)
                harmgen(**segment)
                construction.append(segment)
                success(f"Сценарий {name} добавлен как участок #{len(construction)}")
            except (TypeError, ValueError, OverflowError) as exc:
                error(str(exc))

        elif action == "sum":
            sum_signals = True
            success("Участки будут суммироваться с начала сигнала")

        elif action in ("concat", "sequence"):
            sum_signals = False
            success("Включена последовательная сборка участков")

        elif action == "list":
            continue

        elif action == "remove":
            if len(com) != 2 or not com[1].isdigit():
                error("Использование: remove <номер>")
                continue
            index = int(com[1]) - 1
            if 0 <= index < len(construction):
                construction.pop(index)
                success("Участок удалён")
            else:
                error("Участок не найден")

        elif action == "edit":
            if len(com) < 3 or not com[1].isdigit():
                error("Использование: edit <номер> key=value [...]")
                continue
            index = int(com[1]) - 1
            if not 0 <= index < len(construction):
                error("Участок не найден")
                continue
            try:
                updated = construction[index].copy()
                updated.update(parse_arguments(com[2:]))
                require_settings(updated)
                harmgen(**updated)
                construction[index] = updated
                success(f"Участок #{index + 1} обновлён")
            except (TypeError, ValueError, OverflowError) as exc:
                error(str(exc))

        elif action == "clear":
            construction.clear()
            success("Конструкция очищена")

        elif action == "graph":
            if len(com) >= 2:
                explicit = None
                if len(com) >= 3:
                    try:
                        explicit = int(com[2])
                    except ValueError:
                        error("rate должен быть целым числом")
                        continue
                cmd_graph_file(com[1], explicit, settings)
            else:
                if not construction:
                    error("Нет участков для визуализации")
                    continue
                try:
                    graph_construction(construction, sum_signals)
                except (ValueError, OSError) as exc:
                    error(str(exc))

        elif action == "play":
            if len(com) >= 2:
                explicit = None
                if len(com) >= 3:
                    try:
                        explicit = int(com[2])
                    except ValueError:
                        error("rate должен быть целым числом")
                        continue
                cmd_play_file(com[1], explicit, settings)
            else:
                if not construction:
                    error("Нет участков для прослушивания")
                    continue
                try:
                    play_construction(construction, sum_signals)
                except (ValueError, OSError) as exc:
                    error(str(exc))

        elif action == "build":
            if len(com) != 4:
                error("Использование: build FILENAME w|a raw|conv")
                continue
            filename, mode, output_format = com[1], com[2].lower(), com[3].lower()
            if not construction:
                error("Нет участков для сборки")
                continue
            try:
                signal, _, _ = build_with_segments(construction, sum_signals)
                save_signal(filename, signal, mode, output_format)
                success(f"Сигнал сохранён: {filename}")
                info(f"Участков: {len(construction)}")
                info(f"Всего отсчётов: {len(signal)}")
                info(f"Формат: {output_format.upper()}")
                info(f"Режим: {mode}")
            except (TypeError, ValueError, OSError, OverflowError) as exc:
                error(str(exc))

        else:
            error("Неизвестная команда. Введите help.")


def main():
    settings = dict.fromkeys(REQUIRED)
    try:
        scenarios = load_scenarios()
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        error(f"Не удалось загрузить {SCENARIOS_FILE}: {exc}")
        return 1

    while True:
        content = [
            style("Signal generation utility, by: ocidn; fghthssss; paradigma", "2"),
            "",
            style("MAIN MENU", "1;33"),
            "  [1] settings    Настройки",
            "  [2] generate    Генерация сигнала",
            "  [3] construct   Конструктор сигналов",
            "  [4] scenarios   Сценарии параметров",
            "  [5] help        Справка",
            "  [6] audio       Конвертация WAV/MP3 в сигнал",
            "  [7] play        Прослушать файл (play FILE [RATE])",
            "  [8] graph       Показать график файла (graph FILE [RATE])",
            "  [0] quit        Выход",
        ]
        draw_screen("HARMONIC SIGNAL GENERATOR", content)

        com = read_command("harmgen")
        if not com:
            continue
        action = com[0].lower()

        if action in ("quit", "exit", "0"):
            print(style("\nQuitting!", "36"))
            return 0

        elif action in ("settings", "1"):
            settings_menu(settings)

        elif action in ("generate", "2"):
            if len(com) == 3:
                filename, output_format = com[1], com[2]
                mode = "w"
            elif len(com) == 4:
                filename, mode, output_format = com[1:]
            else:
                error("Использование: generate FILE w|a raw|conv")
                input("Нажмите Enter...")
                continue
            generate_file(settings, filename, mode, output_format)
            input("Нажмите Enter для продолжения...")

        elif action in ("scenarios", "scenario", "script", "4"):
            scenario_menu(scenarios)

        elif action in ("audio", "6"):
            if len(com) not in (5, 6):
                error("Использование: audio INPUT OUTPUT w|a raw|conv [RATE]")
                input("Нажмите Enter...")
                continue

            if len(com) == 6:
                try:
                    target_rate = int(com[5])
                    if target_rate <= 0:
                        raise ValueError
                except ValueError:
                    error("RATE должен быть положительным целым числом")
                    input("Нажмите Enter...")
                    continue
                rate_source = "аргумент"
            elif settings.get("rate"):
                target_rate = int(settings["rate"])
                rate_source = "settings.rate"
            else:
                target_rate = None
                rate_source = ""

            audio_to_signal(com[1], com[2], com[3].lower(), com[4].lower(),
                            target_rate, rate_source)
            input("Нажмите Enter для продолжения...")

        elif action in ("construct", "3"):
            construct_menu(settings, scenarios)

        elif action in ("play", "7"):
            if len(com) >= 2:
                explicit = None
                if len(com) >= 3:
                    try:
                        explicit = int(com[2])
                    except ValueError:
                        error("rate должен быть целым числом")
                        input("Нажмите Enter...")
                        continue
                cmd_play_file(com[1], explicit, settings)
            else:
                try:
                    require_settings(settings)
                    rate = int(settings["rate"])
                    count = int(settings["count"])
                    if count > rate * MAX_BUFFER_SECONDS:
                        info(f"Сигнал длинный ({count / rate:.1f} с), "
                             f"потоковое воспроизведение без графика")
                        play_stream(settings)
                    else:
                        signal = harmgen(**settings)
                        play_with_plot(
                            signal, 32768.0, rate,
                            title=f"Harmonic @ {settings['freq']} Hz, {rate} Гц"
                        )
                except (ValueError, OSError, OverflowError) as exc:
                    error(str(exc))
            input("Нажмите Enter для продолжения...")

        elif action in ("graph", "8"):
            if len(com) < 2:
                error("Использование: graph FILE [RATE]")
                input("Нажмите Enter...")
                continue
            explicit = None
            if len(com) >= 3:
                try:
                    explicit = int(com[2])
                except ValueError:
                    error("rate должен быть целым числом")
                    input("Нажмите Enter...")
                    continue
            cmd_graph_file(com[1], explicit, settings)
            input("Нажмите Enter для продолжения...")

        elif action in ("help", "5"):
            show_help()

        else:
            error("Unknown command. Enter help.")
            input("Нажмите Enter...")


if __name__ == "__main__":
    raise SystemExit(main())