# Qwen2.5-Coder-1.5B Base offline

The original offline bundle contains the Qwen2.5-Coder-1.5B **Base** model in Q4_K_M GGUF format and llama.cpp for Windows x64. Keep the GGUF, the `runtime` folder, and `run_fim.py` together. The launcher uses Python's standard library and connects only to a temporary server bound to `127.0.0.1`. The server loads the local GGUF with `--offline`.

Open PowerShell in this folder and run the demo.

```powershell
python .\run_fim.py
```

To fill in your own code, put one `<FILL>` marker at the insertion point in a UTF-8 file and pass its path. The launcher prints the insertion and leaves the input file intact.

```powershell
python .\run_fim.py .\my_code.py
```

## Sources

- [Ollama model registry](https://ollama.com/library/qwen2.5-coder:1.5b-base) supplies the 986 MB GGUF. Its SHA-256 is `6a77366395772462c84f0c4d226ac404674327cbe78c01e4391cc7e0c698851e`. The model license is in `LICENSE-QWEN.txt`.
- [llama.cpp b12726](https://github.com/ggml-org/llama.cpp/releases/tag/b12726) supplies the runtime. The launcher uses its [code infill endpoint](https://github.com/ggml-org/llama.cpp/blob/b12726/tools/server/README.md#post-infill-for-code-infilling).

## PyTorch MoE

`run_moe_fim.py` loads a local Qwen2.5-Coder-1.5B Base checkpoint and replaces its last two MLPs with four experts per layer. The router selects two experts per token. On initialization, the experts are copies of the Base MLPs and the router is untrained.

The local Base PyTorch safetensors and tokenizer are in `models/Qwen2.5-Coder-1.5B`. They were downloaded from the [official Qwen checkpoint](https://huggingface.co/Qwen/Qwen2.5-Coder-1.5B). The runner loads all checkpoint files from disk. The GGUF in the original offline bundle is for the llama.cpp runner above.

```powershell
python .\offline\run_moe_fim.py --checkpoint "C:\path\to\Qwen2.5-Coder-1.5B"
python .\offline\run_moe_fim.py --checkpoint "C:\path\to\Qwen2.5-Coder-1.5B" .\my_code.py
```

Run these commands from the repository root. If you omit `--checkpoint`, the runner uses `models/Qwen2.5-Coder-1.5B` in the repository. The source file uses one `<FILL>` marker, as in the llama.cpp runner.


## Hybrid self-attention

The PyTorch FIM runner and router trainer accept `--attention-window`. Every fourth decoder layer and the final layer attend to the entire causal prefix. The other layers use a sliding window of the specified size, including the current token. Qwen's grouped-query projections, RoPE, and checkpoint weights are reused. This mode requires a Transformers release supporting Qwen2 `layer_types` and was verified with Transformers 5.22.2.

Run from the repository root.

```powershell
python .\offline\run_moe_fim.py --attention-window 256
python .\offline\train_moe_router.py --device cuda --attention-window 256 --data .\fim_train_multilang.jsonl --output .\checkpoints\qwen_moe_hybrid.safetensors
python .\offline\run_moe_fim.py --moe-weights .\checkpoints\qwen_moe_hybrid.safetensors
```

Training resumes require the original window setting. The FIM CLI reads the window from a hybrid weights file. The window only restricts attention for sequences longer than the window, so use a smaller window than the training token limit to exercise the new layout. Existing commands use normal Qwen attention by default.


## Train the router

Create a UTF-8 JSONL file with one code gap per line. Store the code before, inside, and after the gap under the keys `prefix`, `middle`, and `suffix`.

```json
{"prefix":"def square(n):\n    ","middle":"return n * n","suffix":"\n\nassert square(3) == 9\n"}
```

Run these commands from the repository root. The training command reads up to 100 examples in file order. The output contains the trained routers and expert down projections. Keep the original Base checkpoint for inference.

```powershell
python .\offline\train_moe_router.py --checkpoint .\models\Qwen2.5-Coder-1.5B --data .\fim_train.jsonl --output .\checkpoints\qwen_moe.safetensors --steps 100
python .\offline\run_moe_fim.py --checkpoint .\models\Qwen2.5-Coder-1.5B --moe-weights .\checkpoints\qwen_moe.safetensors
```

`FIMRouterTrainer` freezes the backbone and trains the two routers plus the expert down projections in FP32. It scores the missing span and its end token and adds a load-balancing term. Each step prints the FIM loss, balancing loss, router gradient norm, and the share of top-2 assignments per expert and layer.


## CUDA training with bitsandbytes

Run from the repository root. `--device cuda` requires CUDA and places the entire model there. bitsandbytes loads the frozen Base weights in 4-bit NF4 with double quantization. This mode trains both routers and separate rank-8 expert adapters in FP32. The saved weights include the adapters and routers.

```powershell
python .\offline\train_moe_router.py --device cuda --checkpoint .\models\Qwen2.5-Coder-1.5B --data .\fim_train_multilang.jsonl --output .\checkpoints\qwen_moe_multilang_cuda.safetensors --steps 2048
python .\offline\run_moe_fim.py --checkpoint .\models\Qwen2.5-Coder-1.5B --moe-weights .\checkpoints\qwen_moe_multilang_cuda.safetensors
```

The FIM runner selects the same CUDA backend when it loads an adapter checkpoint.


## VS Code inline suggestions

Open the Qwen project in VS Code. In Run and Debug, select **Qwen FIM (Local)** and press **F5**. The Extension Development Host opens the Python demo. The demo launches without other installed extensions so the inline suggestion comes from Qwen.

In the development window, place your cursor in a Python, Java, JavaScript, or TypeScript file. Click **Qwen FIM** in the status bar or press **Ctrl+Alt+Space** to request a suggestion. Press **Tab** to accept it. The first request loads the local checkpoint into the inference process. The process stays open for later requests and shuts down with the development window.


## Large FIM corpus

For the hosted source, [accept The Stack Dedup's access terms](https://huggingface.co/datasets/bigcode/the-stack-dedup) on your Hugging Face account and run `hf auth login`. The builder pins the dataset revision on the first run, streams Java, Python, JavaScript, and TypeScript, and remembers its committed position. It writes separate train and validation JSONL shards and a manifest. Validation repositories are kept out of training, and each record includes source and license metadata.

Run from the Qwen repository root. The default target is 500,000 training gaps and 1,000 validation gaps per language, subject to how many files pass the filters. The builder defaults to 512 tokens per example, including the FIM markers and EOS.

```powershell
python .\offline\prepare_fim_corpus.py --output .\data\fim-stack
```

To count candidate tokens on CUDA during preparation, run:

```powershell
python .\offline\prepare_fim_corpus.py --device cuda --output .\data\fim-stack-256 --per-language 500000 --max-tokens 256
```

This uses the Qwen tokenizer's CUDA BPE merge path with NVRTC-capable PyTorch. It batches up to 250 source rows and reuses token counts for repeated code fragments. Dataset streaming, text normalization and splitting, unusually long tokenizer pieces, and file export use the CPU. CUDA is optional, and throughput depends on input size and transfer overhead. An existing completed output is verified as usual.

Repeat the same command after an interruption. Keep the conversion database in the output directory. For a smaller pilot, use a different output directory and pass `--per-language 2500 --valid-per-language 100`.

After the manifest has been written, train against the `train` directory. CUDA mode uses a single example per step and defaults to 512 tokens. If a record is longer, it trims the surrounding context while keeping the target. The Base remains in 4-bit NF4, with FP16 compute when native BF16 is unavailable. The routers and adapters remain FP32. Windows and the NVIDIA driver manage any shared GPU memory.

```powershell
python .\offline\train_moe_router.py --device cuda --data .\data\fim-stack\train --output .\checkpoints\qwen_moe_stack.safetensors --steps 2000000 --checkpoint-every 1000 --log-every 100
```

To resume after an interruption, repeat that command with `--resume .\checkpoints\qwen_moe_stack.resume.pt`. Keep the same dataset, token limit, device, and local Base checkpoint. `--steps` is the total target. The resume file stores the model updates, optimizer state, random state, and next data position. The final `.safetensors` file is for inference.
