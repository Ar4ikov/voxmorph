<a id="english"></a>

<div align="center">

<img src="assets/banner.svg" alt="VoxMorph - Real-time voice changer, vocoder, vocaloid, auto-tune" width="100%">

[![CI](https://github.com/Ar4ikov/voxmorph/actions/workflows/ci.yml/badge.svg)](https://github.com/Ar4ikov/voxmorph/actions/workflows/ci.yml)
[![License: MIT OR Apache-2.0](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](#license)
[![Rust 1.88+](https://img.shields.io/badge/rust-1.88%2B-orange.svg?logo=rust)](https://www.rust-lang.org)

**English** | [Русский](#русский)

</div>

VoxMorph is a free, open-source **real-time voice changer** written in Rust. Pitch and formants are shifted independently
(TD-PSOLA), you can auto-tune your voice to a scale, run it through a **vocoder using any audio track as the carrier**,
or retune it to a melody in a **vocaloid-style** mode. The processed sound goes to any audio output - including a
**virtual audio cable**, so it works as a microphone in Discord, OBS, Zoom, Teams, games and browsers.

## Contents

- [Features](#features)
- [Screenshots](#screenshots)
- [Presets](#presets)
- [How it works with every app (virtual cable)](#how-it-works-with-every-app-virtual-cable)
- [Limitations](#limitations)
- [Install / build](#install--build)
- [Quick start](#quick-start)
- [Command line](#command-line)
- [Architecture](#architecture)
- [Tests](#tests) / [Contributing](#contributing) / [License](#license)

## Features

- **Voice changer** - independent pitch and formant shift (-12..+12 semitones each) using streaming TD-PSOLA; unvoiced
  sounds (s, t, f ...) pass through untouched. Optional mix of your original voice.
- **Auto-tune** - snaps your pitch to a key and scale (chromatic, major, minor, harmonic minor, pentatonic major/minor,
  blues, dorian) with adjustable strength and retune speed (0 ms = hard "T-Pain" effect).
- **Robot voice** - monotone voice locked to a fixed frequency.
- **Vocoder** - 8..48-band channel vocoder. The carrier can be **any audio track** (mp3, wav, flac, ogg, m4a, aac, aiff),
  the **built-in synth** (saw/square, unison, chords, drone, playable from the keyboard) or **noise** (whisper).
  Carrier flattening makes even dense music intelligible.
- **Vocaloid-style retune** - your voice is retuned to a melody that comes from a **MIDI file**, a **typed melody**
  (`bpm=100 C4 D4 E4:2 R`), a **melody extracted from any audio track** by pitch tracking, or **live keyboard** notes.
  Optional vibrato, transpose, follow-octave and a synthetic vocoded "choir" layer.
- **30+ presets** (33 built in), plus your own presets saved as JSON, importable and exportable.
- **Effects chain** - noise gate, EQ, drive, bit-crusher, ring modulator, band limiter (telephone / radio), compressor,
  chorus, echo, reverb.
- **Offline file processing** - render a recording through any preset, in the GUI or the CLI.
- **CLI** - `voxmorph-cli` lists devices and presets and renders files without the GUI.
- Separate **monitor output** so you can hear yourself in headphones while the cable carries the result.

## Screenshots

| Voice changer | Vocoder |
|:--:|:--:|
| ![Voice](assets/screenshots/voice.png) | ![Vocoder](assets/screenshots/vocoder.png) |
| **Vocaloid** | **Effects** |
| ![Vocaloid](assets/screenshots/vocaloid.png) | ![Effects](assets/screenshots/effects.png) |
| **Presets** | **Audio setup** |
| ![Presets](assets/screenshots/presets.png) | ![Setup](assets/screenshots/setup.png) |

## Presets

<details open>
<summary>33 built-in presets (run <code>voxmorph-cli presets</code> to list them, including your own)</summary>

| Category | Preset | Description |
|---|---|---|
| Voices | Natural | Your own voice, no processing. |
| Voices | Deep Man | Lower, warmer, bigger. |
| Voices | Giant | Slow and huge. |
| Voices | Woman | Natural higher voice. |
| Voices | Girl / Anime | Bright and cute. |
| Voices | Child | Small voice. |
| Voices | Chipmunk | Helium squeak. |
| Voices | Grandpa | Old, worn and raspy. |
| Voices | Demon | Dark and growling. |
| Voices | Alien | Strange and warbly. |
| Voices | Robot | Monotone android. |
| Voices | Dalek | Ring-modulated exterminator. |
| Effects | Megaphone | Loud-hailer. |
| Effects | Telephone | Old phone line. |
| Effects | Walkie-talkie | Squelchy radio. |
| Effects | 8-bit | Retro console. |
| Effects | Cave | Big wet space. |
| Effects | Stadium | Echoing arena. |
| Effects | Choir | Many of you. |
| Effects | Studio Voice | Clean broadcast polish. |
| Auto-Tune | Auto-Tune Pop | Hard T-Pain style snapping. |
| Auto-Tune | Soft Tune | Gentle pitch correction. |
| Auto-Tune | Pentatonic Locked | Can't sing a wrong note. |
| Vocoder | Classic Robot Vocoder | Talking synth. Hold keys to play it. |
| Vocoder | Choir Vocoder | Voices of a synthetic choir. |
| Vocoder | Pop Vocoder | Wide minor-chord vocoder lead. |
| Vocoder | Track Vocoder | Your voice sings through the loaded track. Load a track and press Play. |
| Vocoder | Whisper | Ghostly whispered speech. |
| Vocoder | Alien Vocoder | Square-wave aliens, formants shifted up. |
| Vocaloid | Vocaloid - Hard Tune | Your voice snapped to the melody, robotic idol style. |
| Vocaloid | Vocaloid - Soft | Smoother glides between notes. |
| Vocaloid | Vocaloid - Synth Singer | Pure synthetic singer driven by your words. |
| Vocaloid | Vocaloid - Duet | Your retuned voice plus a synth double. |

</details>

Your own presets are stored as JSON files in the per-user config directory (`.../VoxMorph/presets`) and show up under
"My presets".

## How it works with every app (virtual cable)

VoxMorph does **not** install a system microphone by itself. Other apps can only pick real or virtual *recording devices*,
so you route VoxMorph through a **virtual audio cable**:

```
 real mic ──► VoxMorph ──► [virtual cable: playback side] ═══► [virtual cable: recording side] ──► Discord / OBS / Zoom ...
                   └──► (optional) headphones: monitor
```

VoxMorph plays the processed voice into the cable's **output (playback) device**; every other app then selects the cable's
**input (recording) device** as its microphone.

> **Honest note:** a virtual audio device needs a kernel/audio driver, which a normal application cannot create and
> VoxMorph cannot bundle. Install one of the free drivers below once; VoxMorph detects cable-like devices and marks them in
> its device lists.

### Windows (VB-CABLE)

1. Install **VB-CABLE** from <https://vb-audio.com/Cable/> (run the setup as administrator, then reboot). VoiceMeeter
   from the same author works too.
2. In VoxMorph: **Input** = your real microphone, **Output** = **`CABLE Input (VB-Audio Virtual Cable)`**.
3. In Discord / OBS / Zoom / Teams / games / browsers choose **`CABLE Output (VB-Audio Virtual Cable)`** as the microphone.
4. To hear yourself, set VoxMorph's **Monitor** to your headphones. Use **headphones** - speakers would feed back into
   the real microphone.
5. In Windows *Sound settings -> Recording -> CABLE Output -> Properties -> Listen*, make sure **"Listen to this device"
   is off** (otherwise you hear everything twice and may get echo).
6. Set the cable and your devices to **48 kHz** (Sound settings -> Properties -> Advanced), to avoid needless resampling.
   VoxMorph processes at 48 kHz internally and resamples at the device edges.

Disable the "noise suppression / auto gain" of the target app if it mangles the processed voice (Discord: Voice & Video).

### macOS (BlackHole)

1. Install **BlackHole 2ch** (<https://existential.audio/blackhole/>, or `brew install blackhole-2ch`).
2. VoxMorph: **Input** = your microphone, **Output** = **BlackHole 2ch**; Monitor = your headphones.
3. In the target app choose **BlackHole 2ch** as the microphone. Grant VoxMorph microphone permission when asked.

### Linux (PulseAudio / PipeWire)

Create a null sink, then use its monitor as a microphone (works on PipeWire via `pipewire-pulse` too):

```bash
pactl load-module module-null-sink sink_name=voxmorph sink_properties=device.description=VoxMorph
# optional: make the monitor show up as a real "microphone" in apps that hide monitors
pactl load-module module-remap-source master=voxmorph.monitor source_name=voxmorph_mic source_properties=device.description=VoxMorph-Mic
```

VoxMorph: **Output** = `VoxMorph` (the null sink). In the target app choose **Monitor of VoxMorph** (or `VoxMorph-Mic`)
as the input. Remove it later with `pactl unload-module module-null-sink`.

<details>
<summary>Checklist if the other app hears nothing / hears an echo</summary>

- VoxMorph output must be the cable's *playback* side; the other app must use the *recording* side. Not the same one.
- Make sure the GUI shows the output level moving while you speak.
- Only one of "Listen to this device" and VoxMorph's monitor should route to your headphones.
- Do not point the monitor at the cable itself.
- Keep all devices at the same sample rate (48 kHz).

</details>

## Limitations

- PSOLA works best on **voiced, monophonic speech or singing** (detectable pitch about 65-800 Hz). Noisy, breathy or
  polyphonic input (several people, music) gives artifacts. **Pure sine whistles are not supported.**
- Extreme **down-shifts below about -9 semitones** degrade quality.
- **Latency:** voice and vocaloid modes add roughly **45 ms** (a fixed ~43 ms analysis delay plus device buffers).
  **Vocoder mode has about 0 ms** processing delay.
- "Vocaloid" here means **retuning / vocoding your own voice** to a melody. It is **not** a neural singing synthesizer and
  cannot sing lyrics for you.
- A virtual cable driver is required for use in other apps and is not bundled (see above).
- Melody extraction from an audio track follows a single dominant pitch; busy mixes give rough results.

## Install / build

Requires Rust **1.88+** (edition 2024).

```bash
# install straight from GitHub
cargo install --git https://github.com/Ar4ikov/voxmorph --locked

# or build from source
git clone https://github.com/Ar4ikov/voxmorph
cd voxmorph
cargo build --release
# binaries: target/release/voxmorph  and  target/release/voxmorph-cli
```

**Linux build dependencies** (Debian/Ubuntu):

```bash
sudo apt install libasound2-dev libudev-dev libxkbcommon-dev libwayland-dev \
  libx11-dev libxcursor-dev libxi-dev libxrandr-dev libgl1-mesa-dev libvulkan-dev
```

Windows and macOS need nothing besides the Rust toolchain. Prebuilt zips / tarballs for tagged versions are attached to
[GitHub Releases](https://github.com/Ar4ikov/voxmorph/releases).

## Quick start

1. Set up a virtual cable (see above) - skip this if you only want to use VoxMorph with headphones or offline files.
2. Run `voxmorph`. Open **Audio setup**: pick your microphone as input and the cable (or speakers) as output.
3. Pick a preset (e.g. *Deep Man* or *Auto-Tune Pop*), speak, and tweak sliders live.
4. **Vocoder:** choose a carrier - synth (hold keys on your keyboard), *Loaded track* (load any audio file, press Play) or noise.
5. **Vocaloid:** type a melody, load a `.mid` file, or extract one from a track, then sing or speak.
6. In Discord/OBS/etc. select the cable's recording device as the microphone.

## Command line

```text
voxmorph-cli devices
voxmorph-cli presets
voxmorph-cli render --voice <in> --out <out.wav> [--preset <name>] [--track <file>]
                    [--midi <file.mid>] [--melody "C4 D4 E4:2"] [--tail <seconds>]
```

```bash
voxmorph-cli devices                                     # inputs/outputs, virtual cables are marked
voxmorph-cli presets                                     # built-in and user presets
voxmorph-cli render --voice me.wav --out deep.wav --preset "Deep Man"
voxmorph-cli render --voice me.mp3 --out robot.wav --preset "Track Vocoder" --track song.flac
voxmorph-cli render --voice me.wav --out sing.wav --preset "Vocaloid - Hard Tune" --melody "bpm=100 C4 D4 E4:2 R G4"
voxmorph-cli render --voice me.wav --out sing.wav --preset "Vocaloid - Soft" --midi tune.mid
```

`--voice` and `--track` accept wav, mp3, flac, ogg, m4a, aac and aiff. `--track` is the vocoder carrier / backing
track, `--midi` and `--melody` drive Vocaloid mode. Melody syntax: optional `bpm=N`, notes like `C4`, `F#3`, durations in
beats after a colon (`G4:2`), `R` for a rest.

## Architecture

```text
src/
  params.rs        all settings as plain serde data (Settings, scales, carriers, chords, FX)
  presets.rs       built-in presets, user preset storage, app config
  engine.rs        device-agnostic real-time engine + offline renderer (no alloc / locks in process)
  io.rs            live audio runtime on top of cpal, device listing, virtual cable detection
  audio_file.rs    decoding (Symphonia), WAV writing        resample.rs   streaming cubic resampler
  melody.rs        text notation, MIDI import, melody extraction from audio
  dsp/
    pitch.rs       YIN pitch tracker           psola.rs     streaming TD-PSOLA pitch/formant shifter
    vocoder.rs     channel vocoder             synth.rs     band-limited oscillators, chords, lead
    effects.rs     gate, EQ, drive, crush, ring mod, compressor, chorus, echo, reverb
  gui/             egui / eframe interface     bin/cli.rs   voxmorph-cli
```

Settings are shared with the audio thread lock-free (`ArcSwap`), audio crosses device boundaries through `rtrb` ring
buffers, and a tiny resampling-ratio trim absorbs clock drift between the microphone and the output device. The engine
runs at 48 kHz; the live runtime and the offline renderer use the very same code.

## Tests

```bash
cargo test --release
```

The suite checks, among others: PSOLA octave shifts and pitch ratios, fixed-pitch robot, scale snapping, formant movement
(FFT), stability on silence and noise, every built-in preset (finite, audible, no clipping, real-time margin),
vocoder / vocaloid pitch and level behavior, MIDI import, melody extraction and WAV round-trips.

## Contributing

Issues and pull requests are welcome - see [CONTRIBUTING.md](CONTRIBUTING.md). Run `cargo fmt`,
`cargo clippy --all-targets -- -D warnings` and `cargo test --release` before submitting.

## License

Licensed under either of [Apache License 2.0](LICENSE-APACHE) or [MIT license](LICENSE-MIT) at your option.
Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in VoxMorph by you shall be
dual licensed as above, without any additional terms or conditions.

---


### Troubleshooting: the voice "pumps" or fades in waves in Discord

Turn off Discord's own processing (Settings > Voice & Video): Echo Cancellation, Noise Suppression = None, Automatic Gain Control, Advanced Voice Activity; set the input sensitivity manually or use Push-to-Talk. Use the plain **CABLE Input** as VoxMorph's output (not "CABLE In 16ch"). The *Send test tone* switch in Setup lets you confirm in Discord's mic test that the signal arrives perfectly steady.

<a id="русский"></a>

<div align="center">

[English](#english) | **Русский**

</div>

# VoxMorph на русском

VoxMorph - бесплатный open-source **голосовой преобразователь в реальном времени** на Rust. Высота тона и форманты
меняются независимо (TD-PSOLA), голос можно подтянуть к гамме (авто-тюн), пропустить через **вокодер с любым аудиотреком
в роли несущей** или перестроить под мелодию в режиме **в стиле вокалоида**. Результат уходит на любое звуковое
устройство вывода, в том числе на **виртуальный аудиокабель** - так программа работает как микрофон в Discord, OBS, Zoom,
Teams, играх и браузерах.

## Содержание

- [Возможности](#возможности)
- [Скриншоты](#скриншоты)
- [Пресеты](#пресеты)
- [Как подключить к любому приложению](#как-подключить-к-любому-приложению-виртуальный-кабель)
- [Ограничения](#ограничения)
- [Установка и сборка](#установка-и-сборка)
- [Быстрый старт](#быстрый-старт)
- [Командная строка](#командная-строка)
- [Архитектура](#архитектура)
- [Тесты, вклад, лицензия](#тесты-вклад-лицензия)

## Возможности

- **Смена голоса** - независимый сдвиг высоты и формант (от -12 до +12 полутонов) на потоковом TD-PSOLA; глухие звуки
  (с, т, ф ...) проходят без изменений. Можно подмешать исходный голос.
- **Авто-тюн** - прилипание к тональности и гамме (хроматическая, мажор, минор, гармонический минор, пентатоника
  мажорная и минорная, блюз, дорийский лад) с регулировкой силы и скорости (0 мс - жёсткий эффект «T-Pain»).
- **Робот** - монотонный голос на фиксированной частоте.
- **Вокодер** - канальный вокодер на 8-48 полос. Несущей может быть **любой аудиотрек** (mp3, wav, flac, ogg, m4a, aac,
  aiff), **встроенный синтезатор** (пила/меандр, унисон, аккорды, дрон, игра с клавиатуры) или **шум** (шёпот).
  Выравнивание спектра несущей делает разборчивой даже плотную музыку.
- **Ретюн в стиле вокалоида** - ваш голос подстраивается под мелодию из **MIDI-файла**, **набранной вручную мелодии**
  (`bpm=100 C4 D4 E4:2 R`), **мелодии, извлечённой из любого трека** по высоте тона, или **живых нот с клавиатуры**.
  Есть вибрато, транспонирование, режим «держать свою октаву» и слой синтетического вокодированного «хора».
- **Более 30 пресетов** (33 встроенных), а также свои пресеты в JSON с импортом и экспортом.
- **Цепочка эффектов** - шумовой гейт, эквалайзер, перегруз, биткрашер, кольцевой модулятор, ограничение полосы
  (телефон / рация), компрессор, хорус, эхо, реверб.
- **Обработка файлов офлайн** - прогон записи через любой пресет в GUI или CLI.
- **CLI** - `voxmorph-cli` показывает устройства и пресеты и обрабатывает файлы без GUI.
- Отдельный **выход мониторинга**: вы слышите себя в наушниках, а в кабель уходит результат.

## Скриншоты

| Смена голоса | Вокодер |
|:--:|:--:|
| ![Voice](assets/screenshots/voice.png) | ![Vocoder](assets/screenshots/vocoder.png) |
| **Вокалоид** | **Эффекты** |
| ![Vocaloid](assets/screenshots/vocaloid.png) | ![Effects](assets/screenshots/effects.png) |
| **Пресеты** | **Настройка звука** |
| ![Presets](assets/screenshots/presets.png) | ![Setup](assets/screenshots/setup.png) |

## Пресеты

Встроенные пресеты (названия в программе английские):

| Категория | Пресеты |
|---|---|
| Голоса (12) | Natural, Deep Man, Giant, Woman, Girl / Anime, Child, Chipmunk, Grandpa, Demon, Alien, Robot, Dalek |
| Эффекты (8) | Megaphone, Telephone, Walkie-talkie, 8-bit, Cave, Stadium, Choir, Studio Voice |
| Авто-тюн (3) | Auto-Tune Pop, Soft Tune, Pentatonic Locked |
| Вокодер (6) | Classic Robot Vocoder, Choir Vocoder, Pop Vocoder, Track Vocoder, Whisper, Alien Vocoder |
| Вокалоид (4) | Vocaloid - Hard Tune, Vocaloid - Soft, Vocaloid - Synth Singer, Vocaloid - Duet |

Описания всех пресетов - в английской таблице выше или командой `voxmorph-cli presets`. Свои пресеты хранятся в виде
JSON в пользовательской папке настроек (`.../VoxMorph/presets`) и показываются в разделе «My presets».

## Как подключить к любому приложению (виртуальный кабель)

VoxMorph **сам не создаёт** микрофон в системе. Другие программы умеют выбирать только настоящие или виртуальные
*устройства записи*, поэтому звук проводят через **виртуальный аудиокабель**:

```
 микрофон ──► VoxMorph ──► [кабель: сторона воспроизведения] ═══► [кабель: сторона записи] ──► Discord / OBS / Zoom ...
                  └──► (по желанию) наушники: мониторинг
```

VoxMorph играет обработанный голос на **выход (устройство воспроизведения) кабеля**, а остальные приложения выбирают
**вход (устройство записи) кабеля** как свой микрофон.

> **Честно:** виртуальному аудиоустройству нужен системный драйвер. Обычное приложение его создать не может, и
> встроить такой драйвер в VoxMorph нельзя. Один раз установите бесплатный драйвер из списка ниже; VoxMorph узнаёт
> устройства, похожие на кабель, и помечает их в списках.

### Windows (VB-CABLE)

1. Установите **VB-CABLE** с <https://vb-audio.com/Cable/> (запуск установщика от администратора, затем перезагрузка).
   Подойдёт и VoiceMeeter от того же автора.
2. В VoxMorph: **Вход** - ваш настоящий микрофон, **Выход** - **`CABLE Input (VB-Audio Virtual Cable)`**.
3. В Discord / OBS / Zoom / Teams / играх / браузерах выберите микрофоном **`CABLE Output (VB-Audio Virtual Cable)`**.
4. Чтобы слышать себя, укажите в VoxMorph **Монитор** - ваши наушники. Используйте именно **наушники**: колонки
   зазвучат в настоящий микрофон и появится обратная связь.
5. В настройках звука Windows (*Запись -> CABLE Output -> Свойства -> Прослушать*) **«Прослушивать с данного
   устройства» должно быть выключено**, иначе всё звучит дважды и возможно эхо.
6. Выставьте кабель и свои устройства на **48 кГц** (Параметры звука -> Свойства -> Дополнительно), чтобы не было лишней
   передискретизации. Внутри VoxMorph работает на 48 кГц и пересчитывает частоту на границах устройств.

Отключите в целевом приложении шумоподавление и автоматическую регулировку усиления, если они портят обработанный голос.

### macOS (BlackHole)

1. Установите **BlackHole 2ch** (<https://existential.audio/blackhole/> или `brew install blackhole-2ch`).
2. VoxMorph: **Вход** - микрофон, **Выход** - **BlackHole 2ch**, Монитор - наушники.
3. В нужном приложении выберите микрофоном **BlackHole 2ch**. Разрешите VoxMorph доступ к микрофону, когда система
   спросит.

### Linux (PulseAudio / PipeWire)

Создайте виртуальный выход (null sink) и используйте его monitor как микрофон (на PipeWire работает через
`pipewire-pulse`):

```bash
pactl load-module module-null-sink sink_name=voxmorph sink_properties=device.description=VoxMorph
# по желанию: monitor как «настоящий» микрофон для приложений, которые скрывают мониторы
pactl load-module module-remap-source master=voxmorph.monitor source_name=voxmorph_mic source_properties=device.description=VoxMorph-Mic
```

В VoxMorph: **Выход** - `VoxMorph` (null sink). В приложении выберите входом **Monitor of VoxMorph** (или `VoxMorph-Mic`).
Убрать: `pactl unload-module module-null-sink`.

<details>
<summary>Если приложение ничего не слышит или слышно эхо</summary>

- Выход VoxMorph - *воспроизведение* кабеля, приложение должно брать *запись* кабеля, а не то же самое устройство.
- Убедитесь, что индикатор выхода в программе двигается, пока вы говорите.
- В наушники должен идти только один путь: либо «Прослушивать с устройства», либо монитор VoxMorph.
- Не направляйте монитор на сам кабель.
- Держите все устройства на одной частоте (48 кГц).

</details>

## Ограничения

- PSOLA лучше всего работает с **озвученной одноголосной речью или пением** (определяемая высота примерно 65-800 Гц).
  Шумный, придыхающий или многоголосый вход (несколько людей, музыка) даёт артефакты. **Чистые синусоидальные
  «свисты» не поддерживаются.**
- Сильное **понижение ниже примерно -9 полутонов** ухудшает качество.
- **Задержка:** в режимах смены голоса и вокалоида около **45 мс** (фиксированные ~43 мс анализа плюс буферы
  устройств). В **режиме вокодера задержка обработки около 0 мс**.
- «Вокалоид» здесь означает **ретюн / вокодирование вашего собственного голоса** под мелодию. Это **не** нейросетевой
  синтезатор пения, и текст за вас он не споёт.
- Для работы в других приложениях нужен драйвер виртуального кабеля; он не входит в комплект.
- Извлечение мелодии из трека следует за одной доминирующей высотой; в плотных миксах результат грубый.

## Установка и сборка

Нужен Rust **1.88+** (edition 2024).

```bash
# установка напрямую из GitHub
cargo install --git https://github.com/Ar4ikov/voxmorph --locked

# или сборка из исходников
git clone https://github.com/Ar4ikov/voxmorph
cd voxmorph
cargo build --release
# бинарники: target/release/voxmorph и target/release/voxmorph-cli
```

**Зависимости для сборки на Linux** (Debian/Ubuntu):

```bash
sudo apt install libasound2-dev libudev-dev libxkbcommon-dev libwayland-dev \
  libx11-dev libxcursor-dev libxi-dev libxrandr-dev libgl1-mesa-dev libvulkan-dev
```

На Windows и macOS кроме Rust ничего не нужно. Готовые архивы для тегированных версий лежат в
[GitHub Releases](https://github.com/Ar4ikov/voxmorph/releases).

## Быстрый старт

1. Настройте виртуальный кабель (см. выше). Если нужны только наушники или офлайн-обработка файлов - пропустите.
2. Запустите `voxmorph`, откройте **Audio setup**: выберите микрофон на входе и кабель (или колонки) на выходе.
3. Выберите пресет (например *Deep Man* или *Auto-Tune Pop*), говорите и крутите ползунки в реальном времени.
4. **Вокодер:** выберите несущую - синтезатор (клавиши на клавиатуре), *Loaded track* (загрузите любой аудиофайл и
   нажмите Play) или шум.
5. **Вокалоид:** введите мелодию, загрузите `.mid` или извлеките мелодию из трека, затем пойте или говорите.
6. В Discord/OBS и т. п. выберите микрофоном записывающее устройство кабеля.

## Командная строка

```text
voxmorph-cli devices
voxmorph-cli presets
voxmorph-cli render --voice <in> --out <out.wav> [--preset <name>] [--track <file>]
                    [--midi <file.mid>] [--melody "C4 D4 E4:2"] [--tail <seconds>]
```

```bash
voxmorph-cli devices                                     # входы и выходы, виртуальные кабели помечены
voxmorph-cli presets                                     # встроенные и пользовательские пресеты
voxmorph-cli render --voice me.wav --out deep.wav --preset "Deep Man"
voxmorph-cli render --voice me.mp3 --out robot.wav --preset "Track Vocoder" --track song.flac
voxmorph-cli render --voice me.wav --out sing.wav --preset "Vocaloid - Hard Tune" --melody "bpm=100 C4 D4 E4:2 R G4"
voxmorph-cli render --voice me.wav --out sing.wav --preset "Vocaloid - Soft" --midi tune.mid
```

`--voice` и `--track` принимают wav, mp3, flac, ogg, m4a, aac, aiff. `--track` - несущая вокодера или фоновый трек,
`--midi` и `--melody` управляют режимом вокалоида. Синтаксис мелодии: необязательное `bpm=N`, ноты вида `C4`, `F#3`,
длительность в долях после двоеточия (`G4:2`), `R` - пауза.

## Архитектура

Кратко: `params.rs` - все настройки как данные serde; `presets.rs` - пресеты и конфиг; `engine.rs` - не зависящий от
устройств движок реального времени и офлайн-рендер (без аллокаций и блокировок в `process`); `io.rs` - живой звук через
cpal и определение виртуальных кабелей; `audio_file.rs` - декодирование (Symphonia) и запись WAV; `melody.rs` - текстовая
нотация, MIDI, извлечение мелодии; `dsp/` - YIN-детектор тона, TD-PSOLA, вокодер, синтезатор, эффекты; `gui/` -
интерфейс на egui/eframe; `bin/cli.rs` - `voxmorph-cli`. Настройки передаются в аудиопоток без блокировок (`ArcSwap`),
звук между устройствами идёт через кольцевые буферы `rtrb`, а крошечная подстройка коэффициента передискретизации гасит
расхождение тактовых частот. Живой режим и офлайн-рендер используют один и тот же код движка.

## Тесты, вклад, лицензия

```bash
cargo test --release
```

Тесты проверяют сдвиг PSOLA и отношения высот, робота, прилипание к гамме, смещение формант (FFT), устойчивость на
тишине и шуме, каждый встроенный пресет (конечные значения, слышимость, отсутствие клиппинга, запас по реальному
времени), поведение вокодера и вокалоида, импорт MIDI, извлечение мелодии и чтение/запись WAV.

Вклад приветствуется - см. [CONTRIBUTING.md](CONTRIBUTING.md). Перед PR выполните `cargo fmt`,
`cargo clippy --all-targets -- -D warnings` и `cargo test --release`.

Лицензия: на выбор [Apache License 2.0](LICENSE-APACHE) или [MIT](LICENSE-MIT).

<p align="center"><a href="#voxmorph-is-a-free-open-source-real-time-voice-changer-written-in-rust-pitch-and-formants-are-shifted-independently">Back to English</a></p>


### Голос «качает» или затухает волнами в Discord

Отключите обработку в самом Discord (Настройки → Голос и видео): эхоподавление, шумоподавление (Нет), автоматическую регулировку усиления и расширенную активацию по голосу; чувствительность выставьте вручную или используйте режим рации. Выходом VoxMorph выбирайте обычный **CABLE Input**, а не «CABLE In 16ch». Переключатель *Send test tone* на вкладке Setup позволяет проверить в тесте микрофона Discord, что сигнал приходит ровным.
