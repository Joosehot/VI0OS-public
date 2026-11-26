# Quickstart

VO (VI0OS, "Sixty OS") starts into its own shell. From there you add a model,
load it and talk to it. Other programs can use the same models through an
OpenAI-compatible API at the same time.

This is the hosted build: VO runs as a window on Windows. It was tested on
Windows 11 with an RTX 4070 (12 GB) and the CUDA Toolkit 12.4.

## 1. Start VO

You need an NVIDIA GPU with a current driver, the CUDA Toolkit 12.x (VO
compiles its GPU kernels with it the first time it starts) and Rust.

```
cargo build --release
vo.cmd
```

`vo.cmd` can also be double-clicked. VO shows its banner and a prompt:

```
Sixty OS - Always on the clock

NVIDIA GeForce RTX 4070, 12.0 GB VRAM · API for other programs: http://127.0.0.1:6060/v1
No models yet. Add one:  add <path or url of a .gguf file>

vo>
```

## 2. Add a model

`add` takes a GGUF file from your disk or from the web and puts it in VO's
model store (the `models` folder).

```
vo> add https://huggingface.co/bartowski/Llama-3.2-1B-Instruct-GGUF/resolve/main/Llama-3.2-1B-Instruct-Q4_K_M.gguf
Downloading ...
Added llama-3.2-1b (llama, 16 layers, 0.75 GB). Try:  chat llama-3.2-1b
```

- A path works the same way: `add C:\Downloads\some-model.gguf`. Put a path
  with spaces in "double quotes".
- VO names the model from the file name. To choose the name yourself, write
  it after the file: `add <path or url> small`.
- VO runs Llama, Qwen 2 and Phi-3 models stored as Q4_K_M, Q5_K_M, Q6_K,
  Q8_0, F16 or F32. It says so when a file is something else, and adds
  nothing.

## 3. Chat

```
vo> chat llama-3.2-1b
you> What is a page cache?
llama-3.2-1b> A page cache is ...
(48 tokens · first after 0.02 s · 260 tokens/s)
you> /exit
```

The first question loads the model into VRAM, which takes a second or two.
In a chat:

- `/exit` leaves the chat;
- `/clear` forgets the conversation;
- Ctrl+C stops an answer.

For one answer without a chat: `ask llama-3.2-1b "What is a page cache?"`

## The commands

| command | what it does |
|---|---|
| `models` | the models and where each one is: on disk, in RAM, in VRAM |
| `load <model>` | bring a model into VRAM now |
| `unload <model>` | take it out of VRAM |
| `chat <model>` | talk with a model |
| `ask <model> "<prompt>"` | one answer |
| `status` | VRAM, RAM, queue and tokens a second, live (any key returns) |
| `add <path or url> [name]` | bring a GGUF model into the model store |
| `log` | what the scheduler decided lately, and why |
| `help`, `clear`, `shutdown` | the list of commands, an empty screen, stop VO |

- **Tab** completes commands, model names and file paths.
- The **up and down arrows** bring back earlier lines, also from earlier
  sessions.
- The start of a model's name is enough: `chat ll`.

You do not have to load and unload by hand. When a model is asked for, VO
brings it into VRAM. When VRAM is full, VO takes out the model that is needed
least. Models that were used lately stay ready in RAM, so they come back in
about a second.

## Other programs

While the shell runs, the API runs too:

```
curl http://127.0.0.1:6060/v1/chat/completions -H "Content-Type: application/json" -d "{\"model\": \"llama-3.2-1b\", \"messages\": [{\"role\": \"user\", \"content\": \"Hello\"}]}"
```

`GET /v1/models` lists the models. Any OpenAI client works with the base
URL `http://127.0.0.1:6060/v1`; the API key can be anything.

## Where things are

| | |
|---|---|
| `vi0os.toml` | the settings and the list of models; `add` writes to it |
| `models/` | the model store |
| `logs/vi0os.log` | every decision of the scheduler |
| `logs/<model>.log` | each model's own log |

## When something goes wrong

- **A model does not load.** VO says why in one line and keeps running. The
  line names the model's log. A model that failed is tried again when you
  type `load <model>`.
- **"another program already has the address".** VO is running already, or
  another program uses port 6060. `listen` in `vi0os.toml` sets the address.
- **A model's process dies in the middle of an answer.** The answer ends
  with a message, and VO starts the model again the next time it is asked.

## The bare-metal build, in QEMU

The same shell runs on VO's own kernel, with no Windows under it. This build
has no GPU driver yet, so it cannot run models: it shows the machine and takes
`status`, `help`, `clear`, `reboot` and `shutdown`.

```
powershell -ExecutionPolicy Bypass -File scripts\qemu.ps1 -Window
```

It needs QEMU in `C:\Program Files\qemu`. Type in QEMU's window. The terminal
you started it from is VO's serial line, and the shell works there too.

## Without the shell

To run VO without the shell, for a server or the benchmarks:
`target\release\vi0os.exe serve` (a live screen) or
`target\release\vi0os.exe --quiet` (no output).
