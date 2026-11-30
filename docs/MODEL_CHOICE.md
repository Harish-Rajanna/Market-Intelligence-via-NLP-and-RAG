# Which LLM to use
*This file: why the model in the original .env cannot be used for the submission, and the options.*

- Track B requires a model of **8B parameters or less**. The app refuses to start otherwise, including when
  the size cannot be read from the name (then set `EP_LLM_MODEL_SIZE_B`), and rejects a reply from a larger model.
- `openai/gpt-oss-120b` is 120B, and `openai/gpt-oss-20b` is 20B. Both exceed the cap.
- Groq shut down `llama-3.1-8b-instant` for free and developer keys on 16 August 2026
  (https://console.groq.com/docs/deprecations).

## In use: course endpoint
`Qwen/Qwen2.5-7B-Instruct-AWQ` (7B, within the cap). Set it with the course URL and key in `.env`.
The course LLM URL is plain `http`, so the key and report text travel unencrypted: do not reuse that key anywhere
else, and ask the course team whether an `https` address exists.

## Other options
1. **Course-provided endpoint** (ask your mentor first; the Track B template says one is supplied).
2. **Ollama on your computer** (free, no quota). Install from ollama.com, run `ollama pull llama3.1:8b`, then set
   `EP_LLM_BASE_URL=http://localhost:11434/v1`, `EP_LLM_API_KEY=ollama`, `EP_LLM_MODEL=llama3.1:8b`, `EP_TPM_LIMIT=0`.
   Expect slow answers without a GPU; `qwen2.5:3b` is a lighter choice. Ask your mentor whether a local
   endpoint is acceptable.
3. **Another hosted provider** that still serves a model of 8B or less through an OpenAI-compatible API.
4. **Dry run only:** keep your current model and add `EP_ALLOW_OVERSIZE=true`. Everything runs, and the dashboard
   and report are stamped NOT TRACK B COMPLIANT.
