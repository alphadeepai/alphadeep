<p align="center">
  <img src="assets/logo.png" alt="AlphaDeep Logo" width="180" />
</p>

<h1 align="center">AlphaDeep Python SDK & CLI</h1>

<p align="center">
  Official Python SDK and CLI for <a href="https://alphadeep.ai">AlphaDeep</a> — fine-tune, benchmark, and deploy custom Vision and LLM LoRA adapters directly from Python or your terminal via AlphaDeep's Streamable HTTP MCP server.
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-blue.svg" alt="MIT License" /></a>
  <img src="https://img.shields.io/badge/python-%3E%3D3.10-blue.svg" alt="Python >= 3.10" />
  <a href="https://alphadeep.ai/examples"><img src="https://img.shields.io/badge/examples-live%20gallery-success.svg" alt="Live Examples" /></a>
  <a href="https://colab.research.google.com/github/alphadeepai/alphadeep/blob/main/examples/fruit_vegetable_detection.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab" /></a>
</p>

## Interactive Notebook

Try the **Fruit & Vegetable Object Detection** walkthrough in Google Colab (based on the live [AlphaDeep example session](https://agent.alphadeep.ai/share/e9bff2bf-2b62-4e0b-b101-e970685ff5f6)):

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/alphadeepai/alphadeep/blob/main/examples/fruit_vegetable_detection.ipynb) — [`examples/fruit_vegetable_detection.ipynb`](examples/fruit_vegetable_detection.ipynb)

---

## Installation

```bash
uv pip install alphadeep
# or with pip:
pip install alphadeep
```

## Authentication

Generate an API token (`ad_...`) in the **API Tokens** modal at [agent.alphadeep.ai](https://agent.alphadeep.ai), then configure it once via the CLI (stored securely in your OS config directory via `platformdirs`, e.g. `~/.config/alphadeep/credentials.json` on Linux) or via environment variable:

```bash
alphadeep auth token ad_YOUR_TOKEN_HERE
# or:
export ALPHADEEP_API_TOKEN=ad_YOUR_TOKEN_HERE
```

---

## Examples

### 1. Object Detection (Base vs. Fine-Tuned LoRA)

Create a workspace session with context-manager syntax (`with client.create_session(...) as s:`), reserve a deterministic 20% holdout split, benchmark `zero_adapter`, fine-tune a custom detector, and deploy:

```python
from alphadeep import AlphaDeepClient

client = AlphaDeepClient()

with client.create_session("Civic Infra Detector", modality="vision") as s:
    # Import annotated imagery (or use s.upload("./local_images/"))
    s.import_hf("Francesco/road-signs-6ih4y", limit=80)
    s.audit()
    s.holdout(ratio=0.2, seed=42)

    # 1. Baseline zero-shot evaluation
    base = s.evaluate(lora_name="zero_adapter", task_type="object-detection", wait=True)

    # 2. Fine-tune custom LoRA adapter -> returns a stateful Adapter handle
    model = s.finetune(lora_name="civic_infra_v1", task_type="object-detection", epochs=4, lr=0.02, wait=True)

    # 3. Post-training evaluation & deployment (no need to repeat lora_name or task_type!)
    lora = model.evaluate(wait=True)
    model.deploy()

    # 4. Real-time prediction on a local image
    pred = model.predict("./test_sign.jpg", classes=["stop", "bus stop"])
    print("Base mAP@50:", base["metadata"]["primaryValue"], "-> LoRA:", lora["metadata"]["primaryValue"])
    print("Prediction:", pred)
```

### 2. Instance & Semantic Mask Segmentation

Train a pixel-accurate mask segmentation adapter (e.g., road surface pothole inspection) and run batch mask inference on the holdout split:

```python
from alphadeep import AlphaDeepClient

client = AlphaDeepClient()

with client.create_session("Pothole Segmentation", modality="vision") as s:
    s.upload("./road_inspection_dataset/")  # fast multipart upload via /api/v1/sessions/:id/upload
    s.holdout(ratio=0.2, seed=42)

    model = s.finetune(lora_name="pothole_seg_v1", task_type="segmentation", epochs=4, wait=True)
    eval_res = model.evaluate(classes=["pothole"], wait=True)
    masks = model.segment(["pothole"], target_set="holdout", wait=True)
    print("Holdout mIoU / mAP@50:", eval_res["metadata"])
```

### 3. Compliant Document & Invoice OCR

Fine-tune an OCR adapter on scanned receipts, permits, or underwriting forms and measure Character Error Rate (CER) reduction:

```python
from alphadeep import AlphaDeepClient

client = AlphaDeepClient()

with client.create_session("Invoice OCR", modality="vision") as s:
    s.import_hf("katanaml-org/invoices-donut-data-v1", limit=80)
    s.holdout(ratio=0.2, seed=42)

    base = s.evaluate(lora_name="zero_adapter", task_type="ocr", wait=True)
    model = s.finetune(lora_name="invoice_ocr_v1", task_type="ocr", epochs=4, wait=True)
    lora = model.evaluate(wait=True)
    extracted = model.predict("./sample_invoice.png")
    print("CER:", base["metadata"]["metrics"]["cer"], "->", lora["metadata"]["metrics"]["cer"])
    print("Extracted:", extracted)
```

### 4. Domain-Specific LLM Text Fine-Tuning (`text-sft`)

Synthesize grounded Q&A pairs from a regulatory brief (or import a dataset from Hugging Face), fine-tune a tenant-isolated Gemma 4 E2B LoRA adapter, and run inference:

```python
from alphadeep import AlphaDeepClient

client = AlphaDeepClient()

with client.create_session("EU Policy & Risk Triage", modality="text") as s:
    s.generate_text_dataset(
        "EU AI Act, NIS2, and DORA compliance classification Q&A",
        count=80,
    )
    s.audit(task_type="text-sft")
    s.holdout(ratio=0.2, seed=42)

    model = s.finetune(lora_name="policy_triage_v1", task_type="text-sft", epochs=4, lr=2e-4, wait=True)
    eval_res = model.evaluate(wait=True)
    reply = model.predict("Classify the primary regulation for cloud incident reporting within 24h.")
    print("Eval Token F1:", eval_res["metadata"]["primaryValue"])
    print("Reply:", reply)
```

### 5. Document RAG Knowledge Base

Upload PDF/Markdown manuals, index them with EmbeddingGemma 2 + `pgvector`, and run grounded retrieval + RAG-augmented inference:

```python
from alphadeep import AlphaDeepClient

client = AlphaDeepClient()

with client.create_session("Compliance RAG", modality="text") as s:
    s.upload("./docs/dora_sop.pdf")
    s.index_kb()
    hits = s.search_kb("ICT incident reporting timeline", top_k=5)
    answer = s.predict(
        "What is the initial notification deadline for major ICT incidents?",
        lora_name="zero_adapter",
        task_type="text-sft",
        use_rag=True,
    )
    print("Sources:", hits)
    print("Answer:", answer)
```

### 6. Use Deployed Text LoRA Adapters with the OpenAI SDK

AlphaDeep exposes an OpenAI-compatible `/api/v1/chat/completions` and `/api/v1/models` endpoint (`model="<session_id>/<lora_name>"`), so you can drop any deployed Gemma 4 LoRA adapter straight into the `openai` SDK, LangChain, or LlamaIndex:

```python
from openai import OpenAI

client = OpenAI(
    base_url="https://agent.alphadeep.ai/api/v1",
    api_key="ad_YOUR_TOKEN_HERE",
)

resp = client.chat.completions.create(
    model="<session_id>/policy_triage_v1",
    messages=[{"role": "user", "content": "Summarize NIS2 incident notification deadlines."}],
)
print(resp.choices[0].message.content)
```

---

## CLI Quickstart

```bash
# Inspect dynamically exposed MCP tools
alphadeep mcp tools

# Manage sessions
alphadeep sessions list
alphadeep sessions create --title "My Detector" --modality vision

# Upload local files & configure holdout split
alphadeep data upload <session_id> ./images/
alphadeep data holdout <session_id> --ratio 0.2

# Train, evaluate, deploy, and predict
alphadeep train <session_id> --lora detector_v1 --task object-detection --epochs 4 --wait
alphadeep eval <session_id> --lora detector_v1 --task object-detection --wait
alphadeep deploy <session_id> --lora detector_v1 --task object-detection
alphadeep predict <session_id> --lora detector_v1 --image ./test.jpg --classes defect

# Call any MCP tool directly
alphadeep mcp call audit_dataset --arg session_id=<session_id> --json
```

---

## License

MIT License — see [LICENSE](LICENSE) for details.
