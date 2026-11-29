# vastx

vastx makes it easy to run open models if you don't have a GPU.

There are some other benefits but this is mostly just a recreational exercise for me.

## Setup

```sh
git clone https://github.com/ridoy/vastx.git
cd vastx
cargo install --path .
```

## Usage

Run `vastx`. First run prompts you to log in to vast.ai.

Then just pick a model, pick a GPU, wait a bit, and you're live. Chat with your newly spawned bot in the shell that appears.

Available models: qwen2.5-1.5b, qwen3-8b, mistral-7b, deepseek-r1-7b. There's no reason it can't be any arbitrary model, I just haven't added that capability yet.

Some other commands:
```
vastx ps             # lists running instances
vastx connect <id>   # connects to instance with id <id>
vast down <id>       # destroys instance so you stop getting billed
```

# What's next?

- [ ] Better chat UI. Should basically open a shell that lets you send messages. cURLing it is a crappy UX
- [ ] More models to select. E.g. providing a HuggingFace URL, object hosted on S3 or R2, local finetuned models...
- [ ] Multi-GPU setups. Need to research this more, but in principle one should be able to split layers across machines to enable larger models.
- [ ] Make it available on Homebrew. Because I want this readme to say "`brew install vastx && vastx` is all you need to run {Qwen, Kimi, Deepseek, etc...}". Or maybe "Chat with an open model in 3 minutes with `brew install vastx && vastx`"

