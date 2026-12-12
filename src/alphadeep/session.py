"""Session-scoped workflow helpers for AlphaDeep (sync and async, context-manager compatible)."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

from typing_extensions import Self

from .adapter import Adapter, AsyncAdapter
from .exceptions import AlphaDeepError, AlphaDeepJobTimeoutError

if TYPE_CHECKING:
    from .client import AlphaDeepClient, AsyncAlphaDeepClient

ProgressCallback = Callable[[dict[str, Any]], None]


def _expand_upload_paths(paths: str | Path | Sequence[str | Path]) -> list[Path]:
    """Expand files, directories, or globs into a deduplicated sorted list of existing file Paths."""
    items = [paths] if isinstance(paths, (str, Path)) else list(paths)
    collected: list[Path] = []
    seen: set[Path] = set()

    for item in items:
        p = Path(item).expanduser()
        if p.is_dir():
            for child in sorted(p.rglob("*")):
                if child.is_file() and not child.name.startswith("."):
                    resolved = child.resolve()
                    if resolved not in seen:
                        seen.add(resolved)
                        collected.append(child)
        elif p.is_file():
            resolved = p.resolve()
            if resolved not in seen:
                seen.add(resolved)
                collected.append(p)
        else:
            # Support glob patterns like "./images/*.jpg"
            parent = p.parent if str(p.parent) != "" else Path(".")
            for match in sorted(parent.glob(p.name)):
                if match.is_file():
                    resolved = match.resolve()
                    if resolved not in seen:
                        seen.add(resolved)
                        collected.append(match)

    if not collected:
        raise AlphaDeepError(f"No files found matching: {paths!r}")
    return collected


class AsyncSession:
    """Async AlphaDeep session bound to a `session_id` (supports `async with`)."""

    def __init__(
        self,
        client: AsyncAlphaDeepClient,
        session_id: str,
        *,
        title: str | None = None,
        modality: str | None = None,
        web_url: str | None = None,
    ) -> None:
        self._client = client
        self.id = session_id
        self.title = title
        self.modality = modality
        self.web_url = web_url or f"{client.base_url}/chat/{session_id}"

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, exc_type: object, exc: object, tb: object) -> None:
        # Remote AlphaDeep workspace remains persisted for web inspection.
        return None

    async def call_tool(self, name: str, **kwargs: Any) -> Any:
        """Invoke any MCP tool scoped to this session."""
        return await self._client.call_tool(name, session_id=self.id, **kwargs)

    # --- Data & Dataset Operations ---

    async def upload(
        self,
        paths: str | Path | Sequence[str | Path],
        *,
        batch_size: int = 10,
        max_batch_bytes: int = 15 * 1024 * 1024,
    ) -> dict[str, Any]:
        """Upload local files or directories via `POST /api/v1/sessions/{id}/upload`.

        Supports images, `.jsonl`/`.csv` text datasets, and `.pdf`/`.md`/`.txt` documents.
        Automatically chunks by both `batch_size` and `max_batch_bytes` (15 MiB default).

        Args:
            paths: A file path, directory (scanned recursively), glob pattern, or sequence of paths.
            batch_size: Maximum number of files uploaded per multipart request (default `10`).
            max_batch_bytes: Maximum total file bytes per multipart request (default `15 MiB`).

        Returns:
            Dict with `sessionId`, `uploaded` file count, and uploaded `files` metadata.
        """
        files = _expand_upload_paths(paths)
        return await self._client.upload_multipart(
            self.id,
            files,
            batch_size=batch_size,
            max_batch_bytes=max_batch_bytes,
        )

    async def import_hf(
        self,
        dataset_id: str,
        *,
        limit: int = 100,
        split: str | None = None,
        task_type: str | None = None,
        config: str | None = None,
        api_key: str | None = None,
        **extra: Any,
    ) -> Any:
        """Import images or text datasets from a Hugging Face repo into this session.

        Supports Parquet-backed datasets, raw image repos, and JSONL/CSV/JSON text repos,
        plus private/gated datasets via `api_key`.

        Args:
            dataset_id: Hugging Face dataset identifier (e.g., `"microsoft/cats_vs_dogs"`).
            limit: Number of samples to import (max `200` for images, `2000` for text rows).
            split: Optional dataset split name (e.g., `"train"`, `"validation"`, `"test"`).
            task_type: Target workflow (`"text-sft"`, `"object-detection"`, `"classification"`,
                `"segmentation"`, `"ocr"`, `"captioning"`). Auto-detected if omitted.
            config: Optional Hugging Face dataset config/subset name.
            api_key: Optional Hugging Face access token for private or gated datasets.
            **extra: Additional MCP tool args (`subfolder`, `random`, `prompt_field`,
                `completion_field`, `system_prompt`).

        Returns:
            Import summary with ingested file/row counts and annotation stats.
        """
        args: dict[str, Any] = {"dataset_id": dataset_id, "limit": limit, **extra}
        if split is not None:
            args["split"] = split
        if task_type is not None:
            args["task_type"] = task_type
        if config is not None:
            args["config"] = config
        if api_key is not None:
            args["api_key"] = api_key
        return await self.call_tool("import_huggingface_dataset", **args)

    async def use_public_dataset(self, dataset_name: str) -> Any:
        """Copy a built-in public dataset into this session for analysis and training.

        Args:
            dataset_name: Name of the public dataset (e.g., `"airport_drone"`).

        Returns:
            Copy summary with file count and GCS session path.
        """
        return await self.call_tool("use_public_dataset", dataset_name=dataset_name)

    async def list_files(self) -> Any:
        """List and inspect files in this session, including sizes and annotation presence.

        Returns:
            File listing and annotation summary for the session.
        """
        return await self.call_tool("list_session_files")

    async def audit(self, task_type: str | None = None) -> Any:
        """Audit the session dataset for completeness, class balance, and integrity.

        For vision sessions, computes class distributions and image integrity.
        For `text-sft` sessions, computes row counts, label completeness, token lengths,
        duplicate prompts, and invalid rows.

        Args:
            task_type: Optional task type override (`"text-sft"` for text sessions).

        Returns:
            Detailed audit report dictionary.
        """
        args = {"task_type": task_type} if task_type else {}
        return await self.call_tool("audit_dataset", **args)

    async def holdout(
        self,
        *,
        method: str = "random",
        ratio: float | None = 0.2,
        pattern: str | None = None,
        seed: int = 42,
    ) -> Any:
        """Designate a subset of images or text rows as an evaluation holdout set.

        Holdout items are strictly excluded from fine-tuning (`target_set="train"`) and
        automatically targeted during model evaluation (`target_set="holdout"`).

        Args:
            method: Holdout method: `"random"` (percentage split), `"regex"` (pattern matching),
                `"clear"` (remove holdout set), or `"status"` (inspect current split).
            ratio: Fraction of dataset to hold out when `method="random"` (e.g., `0.2` for 20%).
            pattern: Regex matching filenames (vision) or prompt/completion/row_id (text)
                when `method="regex"`.
            seed: Random seed for deterministic random splits (default `42`).

        Returns:
            Holdout split summary with train/holdout counts.
        """
        args: dict[str, Any] = {"method": method, "seed": seed}
        if ratio is not None:
            args["ratio"] = ratio
        if pattern is not None:
            args["pattern"] = pattern
        return await self.call_tool("holdout_dataset", **args)

    async def export(self, format: str = "alphadeep-label", task_type: str | None = None) -> Any:
        """Export the session dataset and annotations as a downloadable archive.

        Args:
            format: Export format. For vision: `"alphadeep-label"` (default), `"coco"`, or
                `"yolo"`. For `text-sft`: `"jsonl"` or `"csv"`.
            task_type: Optional modality override (`"vision"` or `"text-sft"`).

        Returns:
            Export payload containing a signed download URL.
        """
        args: dict[str, Any] = {"format": format}
        if task_type is not None:
            args["task_type"] = task_type
        return await self.call_tool("export_dataset", **args)

    async def delete_files(self, **kwargs: Any) -> Any:
        """Delete files, unannotated images, or annotations from this session.

        Args:
            **kwargs: MCP `delete_files` parameters (`files`, `delete_all`, `filter`, `job_id`).

        Returns:
            Deletion summary.
        """
        return await self.call_tool("delete_files", **kwargs)

    # --- Async Vision Inference Tools ---

    async def _dispatch_and_maybe_wait(
        self,
        tool_name: str,
        args: dict[str, Any],
        *,
        wait: bool,
        timeout: int,
        on_progress: ProgressCallback | None,
    ) -> Any:
        res = await self.call_tool(tool_name, **args)
        if not wait or not isinstance(res, dict) or not res.get("job_id"):
            return res
        return await self.wait_for_job(res["job_id"], timeout=timeout, on_progress=on_progress)

    async def detect(
        self,
        classes: list[str],
        *,
        lora_name: str = "zero_adapter",
        target_set: str = "all",
        wait: bool = False,
        timeout: int = 300,
        on_progress: ProgressCallback | None = None,
    ) -> Any:
        """Trigger an asynchronous object detection pipeline on the session dataset.

        Args:
            classes: List of object classes or descriptions to detect.
            lora_name: Model adapter to use (default `"zero_adapter"`).
            target_set: Subset to run inference on: `"all"`, `"train"`, or `"holdout"`.
            wait: If `True`, block until the background job completes.
            timeout: Maximum seconds to wait when `wait=True` (default `300`).
            on_progress: Optional callback invoked with job status dicts while polling.

        Returns:
            Job initiation response (`job_id`, `status`), or final job result if `wait=True`.
        """
        return await self._dispatch_and_maybe_wait(
            "detect",
            {"classes": classes, "lora_name": lora_name, "target_set": target_set},
            wait=wait,
            timeout=timeout,
            on_progress=on_progress,
        )

    async def classify(
        self,
        classes: list[str],
        *,
        lora_name: str = "zero_adapter",
        target_set: str = "all",
        wait: bool = False,
        timeout: int = 300,
        on_progress: ProgressCallback | None = None,
    ) -> Any:
        """Trigger an asynchronous image classification pipeline on the session dataset.

        Args:
            classes: List of class labels to categorize the images into.
            lora_name: Model adapter to use (default `"zero_adapter"`).
            target_set: Subset to run inference on: `"all"`, `"train"`, or `"holdout"`.
            wait: If `True`, block until the background job completes.
            timeout: Maximum seconds to wait when `wait=True` (default `300`).
            on_progress: Optional callback invoked with job status dicts while polling.

        Returns:
            Job initiation response (`job_id`, `status`), or final job result if `wait=True`.
        """
        return await self._dispatch_and_maybe_wait(
            "classify",
            {"classes": classes, "lora_name": lora_name, "target_set": target_set},
            wait=wait,
            timeout=timeout,
            on_progress=on_progress,
        )

    async def ocr(
        self,
        *,
        lora_name: str = "zero_adapter",
        target_set: str = "all",
        wait: bool = False,
        timeout: int = 300,
        on_progress: ProgressCallback | None = None,
    ) -> Any:
        """Trigger an asynchronous Optical Character Recognition (OCR) pipeline.

        Args:
            lora_name: Model adapter to use (default `"zero_adapter"`).
            target_set: Subset to run inference on: `"all"`, `"train"`, or `"holdout"`.
            wait: If `True`, block until the background job completes.
            timeout: Maximum seconds to wait when `wait=True` (default `300`).
            on_progress: Optional callback invoked with job status dicts while polling.

        Returns:
            Job initiation response (`job_id`, `status`), or final job result if `wait=True`.
        """
        return await self._dispatch_and_maybe_wait(
            "ocr",
            {"lora_name": lora_name, "target_set": target_set},
            wait=wait,
            timeout=timeout,
            on_progress=on_progress,
        )

    async def caption(
        self,
        *,
        lora_name: str = "zero_adapter",
        target_set: str = "all",
        wait: bool = False,
        timeout: int = 300,
        on_progress: ProgressCallback | None = None,
    ) -> Any:
        """Trigger an asynchronous image captioning pipeline on the session dataset.

        Args:
            lora_name: Model adapter to use (default `"zero_adapter"`).
            target_set: Subset to run inference on: `"all"`, `"train"`, or `"holdout"`.
            wait: If `True`, block until the background job completes.
            timeout: Maximum seconds to wait when `wait=True` (default `300`).
            on_progress: Optional callback invoked with job status dicts while polling.

        Returns:
            Job initiation response (`job_id`, `status`), or final job result if `wait=True`.
        """
        return await self._dispatch_and_maybe_wait(
            "captioning",
            {"lora_name": lora_name, "target_set": target_set},
            wait=wait,
            timeout=timeout,
            on_progress=on_progress,
        )

    async def segment(
        self,
        classes: list[str],
        *,
        lora_name: str = "zero_adapter",
        target_set: str = "all",
        wait: bool = False,
        timeout: int = 300,
        on_progress: ProgressCallback | None = None,
    ) -> Any:
        """Trigger an asynchronous instance segmentation pipeline on the session dataset.

        Args:
            classes: List of object classes or descriptions to segment.
            lora_name: Model adapter to use (default `"zero_adapter"`).
            target_set: Subset to run inference on: `"all"`, `"train"`, or `"holdout"`.
            wait: If `True`, block until the background job completes.
            timeout: Maximum seconds to wait when `wait=True` (default `300`).
            on_progress: Optional callback invoked with job status dicts while polling.

        Returns:
            Job initiation response (`job_id`, `status`), or final job result if `wait=True`.
        """
        return await self._dispatch_and_maybe_wait(
            "segmentation",
            {"classes": classes, "lora_name": lora_name, "target_set": target_set},
            wait=wait,
            timeout=timeout,
            on_progress=on_progress,
        )

    # --- Fine-Tuning, Evaluation, Deployment & Real-Time Prediction ---

    def adapter(self, lora_name: str = "zero_adapter", task_type: str = "object-detection") -> AsyncAdapter:
        """Create an `AsyncAdapter` handle for a base or existing LoRA adapter.

        Args:
            lora_name: Adapter name (e.g., `"zero_adapter"` or `"signs_v1"`).
            task_type: Task type (`"object-detection"`, `"classification"`,
                `"segmentation"`, `"ocr"`, `"captioning"`, or `"text-sft"`).

        Returns:
            An `AsyncAdapter` bound to this session, `lora_name`, and `task_type`.
        """
        return AsyncAdapter(self, lora_name=lora_name, task_type=task_type)

    async def finetune(
        self,
        *,
        lora_name: str,
        task_type: str,
        epochs: int | None = None,
        lr: float | None = None,
        target_set: str = "train",
        only_user_annotations: bool = True,
        wait: bool = False,
        timeout: int = 900,
        on_progress: ProgressCallback | None = None,
        **extra: Any,
    ) -> AsyncAdapter:
        """Trigger a LoRA fine-tuning job and return an `AsyncAdapter` handle.

        Args:
            lora_name: Unique adapter name (lowercase + underscores; never reuse names
                across consecutive training runs).
            task_type: Task type: `"text-sft"`, `"object-detection"`, `"classification"`,
                `"segmentation"`, `"ocr"`, or `"captioning"`.
            epochs: Number of training epochs (defaults to `3` for `text-sft`, `1` for vision).
            lr: Learning rate (defaults to `2e-4` for `text-sft`, `0.03` for vision).
            target_set: Dataset split to train on: `"train"` (default, excludes holdout),
                `"holdout"`, or `"all"`.
            only_user_annotations: Train only on ground-truth user annotations (`True` default).
            wait: If `True`, block until fine-tuning completes.
            timeout: Maximum seconds to wait when `wait=True` (default `900`).
            on_progress: Optional callback invoked with job status dicts while polling.
            **extra: Additional hyperparameters (`lora_rank`, `lora_alpha`, `max_seq_len`).

        Returns:
            An `AsyncAdapter` handle bound to `(session, lora_name, task_type)` with
            the underlying job dict in `.job` (also supports `res["status"]` access).
        """
        args: dict[str, Any] = {
            "lora_name": lora_name,
            "task_type": task_type,
            "target_set": target_set,
            "only_user_annotations": only_user_annotations,
            **extra,
        }
        if epochs is not None:
            args["epochs"] = epochs
        if lr is not None:
            args["lr"] = lr
        job = await self._dispatch_and_maybe_wait(
            "finetuning",
            args,
            wait=wait,
            timeout=timeout,
            on_progress=on_progress,
        )
        return AsyncAdapter(self, lora_name=lora_name, task_type=task_type, job=job if isinstance(job, dict) else {})

    async def evaluate(
        self,
        *,
        lora_name: str = "zero_adapter",
        task_type: str,
        target_set: str = "holdout",
        classes: list[str] | None = None,
        iou_threshold: float = 0.5,
        wait: bool = False,
        timeout: int = 600,
        on_progress: ProgressCallback | None = None,
    ) -> Any:
        """Evaluate model performance (`val_loss` and task metrics) against ground-truth labels.

        Measures mAP@50, accuracy, mIoU, CER, or Token F1 / BLEU-4 / Exact Match,
        automatically targeting the holdout split when configured.

        Args:
            lora_name: Adapter to evaluate (`"zero_adapter"` for base model or a trained LoRA name).
            task_type: Task type (`"object-detection"`, `"classification"`, `"segmentation"`,
                `"ocr"`, `"captioning"`, or `"text-sft"`).
            target_set: Subset to evaluate on: `"holdout"` (default), `"train"`, or `"all"`.
            classes: Optional list of class labels (for vision detection/classification/segmentation).
            iou_threshold: IoU threshold for detection/segmentation metrics (default `0.5`).
            wait: If `True`, block until evaluation completes.
            timeout: Maximum seconds to wait when `wait=True` (default `600`).
            on_progress: Optional callback invoked with job status dicts while polling.

        Returns:
            Job initiation response (`job_id`, `status`), or final evaluation metrics if `wait=True`.
        """
        args: dict[str, Any] = {
            "lora_name": lora_name,
            "task_type": task_type,
            "target_set": target_set,
            "iou_threshold": iou_threshold,
        }
        if classes is not None:
            args["classes"] = classes
        return await self._dispatch_and_maybe_wait(
            "evaluate_model",
            args,
            wait=wait,
            timeout=timeout,
            on_progress=on_progress,
        )

    async def deploy(self, *, lora_name: str, task_type: str) -> Any:
        """Deploy a fine-tuned model adapter (or `zero_adapter`) as a serving endpoint.

        Args:
            lora_name: Name of the LoRA adapter to deploy.
            task_type: Task type this adapter is trained for (`"text-sft"` or a vision task).

        Returns:
            Deployment metadata including the serving endpoint URL.
        """
        return await self.call_tool("deployment", lora_name=lora_name, task_type=task_type)

    async def predict(
        self,
        input_data: str | Path | None = None,
        *,
        lora_name: str = "zero_adapter",
        task_type: str | None = None,
        classes: list[str] | None = None,
        messages: list[dict[str, str]] | None = None,
        system_prompt: str | None = None,
        temperature: float = 0.2,
        max_tokens: int = 256,
        use_rag: bool = False,
    ) -> Any:
        """Run real-time single-item inference against a fine-tuned LoRA adapter or `zero_adapter`.

        Consumes 1 compute credit, matching `POST /api/v1/serve/:sessionId/:loraName`.

        Args:
            input_data: Local image file path, `gs://...` GCS image URI, or text prompt string.
            lora_name: Adapter name to run inference with (default `"zero_adapter"`).
            task_type: Task type. Defaults to `"text-sft"` for text sessions or
                `"object-detection"` for vision sessions.
            classes: Target class names for vision detection, classification, or segmentation.
            messages: Multi-turn chat messages (`[{"role": "user", "content": "..."}]`)
                for `text-sft` inference.
            system_prompt: Optional system prompt for `text-sft`.
            temperature: Sampling temperature for `text-sft` (default `0.2`).
            max_tokens: Maximum tokens to generate for `text-sft` (default `256`).
            use_rag: Enable hybrid RAG retrieval from the session knowledge base (`text-sft`).

        Returns:
            Model prediction payload along with `credits_charged` and `credits_remaining`.
        """
        import base64

        args: dict[str, Any] = {"lora_name": lora_name}
        if task_type is not None:
            args["task_type"] = task_type
        if classes is not None:
            args["classes"] = classes

        if messages is not None:
            args["messages"] = messages
            args["temperature"] = temperature
            args["max_tokens"] = max_tokens
            args["use_rag"] = use_rag
            if system_prompt:
                args["system_prompt"] = system_prompt
        elif isinstance(input_data, Path) or (
            isinstance(input_data, str) and Path(input_data).expanduser().is_file()
        ):
            img_path = Path(input_data).expanduser()
            args["image_base64"] = base64.b64encode(img_path.read_bytes()).decode("ascii")
        elif isinstance(input_data, str) and input_data.startswith("gs://"):
            args["gcs_path"] = input_data
        elif isinstance(input_data, str):
            args["prompt"] = input_data
            args["temperature"] = temperature
            args["max_tokens"] = max_tokens
            args["use_rag"] = use_rag
            if system_prompt:
                args["system_prompt"] = system_prompt

        return await self.call_tool("predict", **args)

    async def get_gallery_data(
        self,
        *,
        task_type: str | None = None,
        job_id: str | None = None,
        filter_split: str = "all",
    ) -> Any:
        """Inspect dataset samples, ground-truth annotations, and model predictions as JSON.

        Args:
            task_type: Task type to inspect (`"text-sft"` or a vision task).
            job_id: Optional completed vision inference job ID to overlay model predictions.
            filter_split: Filter items by split: `"all"`, `"train"`, `"holdout"`, or `"none"`.

        Returns:
            Paginated gallery data with `images` or `rows`.
        """
        args: dict[str, Any] = {"filter_split": filter_split}
        if task_type is not None:
            args["task_type"] = task_type
        if job_id is not None:
            args["job_id"] = job_id
        return await self.call_tool("get_gallery_data", **args)

    # --- RAG & Synthetic Text Data ---

    async def index_kb(self, *, source_files: list[str] | None = None, chunk_size: int | None = None) -> Any:
        """Index uploaded PDF, Markdown, or text documents into a searchable RAG Knowledge Base.

        Uses EmbeddingGemma 2 and `pgvector`. Re-indexing a document replaces only that document's chunks.

        Args:
            source_files: Optional list of filenames in this session to index.
                If omitted, all uploaded PDF, Markdown, and text documents are indexed.
            chunk_size: Target chunk size in characters (default `1800`, ~450 tokens).

        Returns:
            Indexing summary with document and chunk counts.
        """
        args: dict[str, Any] = {}
        if source_files is not None:
            args["source_files"] = source_files
        if chunk_size is not None:
            args["chunk_size"] = chunk_size
        return await self.call_tool("index_knowledge_base", **args)

    async def search_kb(self, query: str, *, top_k: int = 5) -> Any:
        """Search the session's RAG Knowledge Base using hybrid vector + keyword retrieval.

        Args:
            query: Search query or question to retrieve relevant excerpts for.
            top_k: Number of top relevant excerpts to retrieve (default `5`, max `12`).

        Returns:
            Matching document chunks with source filenames, page numbers, and scores.
        """
        return await self.call_tool("search_knowledge_base", query=query, top_k=top_k)

    async def generate_text_dataset(self, topic: str, *, count: int = 20, **extra: Any) -> Any:
        """Synthetically generate a single-turn text fine-tuning dataset (JSONL prompt/completion pairs).

        Max 200 rows per call; can be called repeatedly to append more rows.

        Args:
            topic: Domain, task, or persona description (e.g., `"customer support for SaaS"`).
            count: Number of rows to generate (`5`–`200`, default `20`).
            **extra: Optional args (`mode="append"|"replace"`, `system_prompt`, `guidelines`).

        Returns:
            Dataset generation summary with row counts.
        """
        return await self.call_tool("generate_text_dataset", topic=topic, count=count, **extra)

    async def generate_dataset_from_docs(self, *, count: int = 20, style: str = "qa", **extra: Any) -> Any:
        """Generate grounded prompt/completion pairs directly from uploaded session documents.

        Args:
            count: Number of grounded rows to generate (`5`–`200`, default `20`).
            style: Extraction style: `"qa"`, `"support"`, `"instruction"`, or `"troubleshooting"`.
            **extra: Optional args (`source_files`, `mode`, `system_prompt`, `guidelines`).

        Returns:
            Dataset generation summary with row counts and source filenames.
        """
        return await self.call_tool("generate_dataset_from_docs", count=count, style=style, **extra)

    # --- Job Polling ---

    async def get_job_status(self, job_id: str) -> dict[str, Any]:
        """Get the detailed status, progress, and metrics of any background job.

        Args:
            job_id: Unique UUID of the background job.

        Returns:
            Enriched job record (`id`, `type`, `status`, `progress`, `metadata`, `error`).
        """
        return await self.call_tool("get_job_status", job_id=job_id)

    async def wait_for_job(
        self,
        job_id: str,
        *,
        timeout: int = 300,
        poll_interval: float = 3.0,
        on_progress: ProgressCallback | None = None,
    ) -> dict[str, Any]:
        """Poll `get_job_status` until completed/error, invoking `on_progress(job)` if supplied."""
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            job = await self.get_job_status(job_id)
            if on_progress and isinstance(job, dict):
                on_progress(job)
            status = str(job.get("status", "")).lower() if isinstance(job, dict) else ""
            if status == "completed":
                return job
            if status in {"error", "failed"}:
                err_msg = job.get("errorMessage") or job.get("error") or f"Job {job_id} failed"
                raise AlphaDeepError(str(err_msg), details=job)
            await asyncio.sleep(poll_interval)
        raise AlphaDeepJobTimeoutError(f"Timed out waiting for job {job_id} after {timeout}s")


class Session:
    """Synchronous AlphaDeep session bound to a `session_id` (supports `with client.create_session(...) as s:`)."""

    def __init__(self, client: AlphaDeepClient, async_session: AsyncSession) -> None:
        self._client = client
        self._async = async_session
        self.id = async_session.id
        self.title = async_session.title
        self.modality = async_session.modality
        self.web_url = async_session.web_url

    def __enter__(self) -> Self:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        return None

    def call_tool(self, name: str, **kwargs: Any) -> Any:
        """Invoke any MCP tool scoped to this session. See `AsyncSession.call_tool`."""
        return self._client._run(self._async.call_tool(name, **kwargs))

    def upload(
        self,
        paths: str | Path | Sequence[str | Path],
        *,
        batch_size: int = 10,
        max_batch_bytes: int = 15 * 1024 * 1024,
    ) -> dict[str, Any]:
        """Upload local files or directories via `POST /api/v1/sessions/{id}/upload`."""
        return self._client._run(
            self._async.upload(paths, batch_size=batch_size, max_batch_bytes=max_batch_bytes)
        )

    def import_hf(self, dataset_id: str, **kwargs: Any) -> Any:
        """Import images or text rows from Hugging Face. See `AsyncSession.import_hf`."""
        return self._client._run(self._async.import_hf(dataset_id, **kwargs))

    def use_public_dataset(self, dataset_name: str) -> Any:
        """Copy a built-in public dataset into this session. See `AsyncSession.use_public_dataset`."""
        return self._client._run(self._async.use_public_dataset(dataset_name))

    def list_files(self) -> Any:
        """List files and annotations in this session."""
        return self._client._run(self._async.list_files())

    def audit(self, task_type: str | None = None) -> Any:
        """Audit dataset completeness, class balance, and integrity. See `AsyncSession.audit`."""
        return self._client._run(self._async.audit(task_type=task_type))

    def holdout(self, **kwargs: Any) -> Any:
        """Configure a deterministic train/holdout split. See `AsyncSession.holdout`."""
        return self._client._run(self._async.holdout(**kwargs))

    def export(self, format: str = "alphadeep-label", task_type: str | None = None) -> Any:
        """Export the session dataset and annotations. See `AsyncSession.export`."""
        return self._client._run(self._async.export(format=format, task_type=task_type))

    def delete_files(self, **kwargs: Any) -> Any:
        """Delete files or annotations from this session. See `AsyncSession.delete_files`."""
        return self._client._run(self._async.delete_files(**kwargs))

    def detect(self, classes: list[str], **kwargs: Any) -> Any:
        """Trigger object detection on session images. See `AsyncSession.detect`."""
        return self._client._run(self._async.detect(classes, **kwargs))

    def classify(self, classes: list[str], **kwargs: Any) -> Any:
        """Trigger image classification on session images. See `AsyncSession.classify`."""
        return self._client._run(self._async.classify(classes, **kwargs))

    def ocr(self, **kwargs: Any) -> Any:
        """Trigger Optical Character Recognition (OCR) on session images. See `AsyncSession.ocr`."""
        return self._client._run(self._async.ocr(**kwargs))

    def caption(self, **kwargs: Any) -> Any:
        """Trigger image captioning on session images. See `AsyncSession.caption`."""
        return self._client._run(self._async.caption(**kwargs))

    def segment(self, classes: list[str], **kwargs: Any) -> Any:
        """Trigger instance segmentation on session images. See `AsyncSession.segment`."""
        return self._client._run(self._async.segment(classes, **kwargs))

    def adapter(self, lora_name: str = "zero_adapter", task_type: str = "object-detection") -> Adapter:
        """Create an `Adapter` handle for a base or existing LoRA adapter. See `AsyncSession.adapter`."""
        return Adapter(self, self._async.adapter(lora_name=lora_name, task_type=task_type))

    def finetune(self, *, lora_name: str, task_type: str, **kwargs: Any) -> Adapter:
        """Trigger a LoRA fine-tuning job and return an `Adapter` handle. See `AsyncSession.finetune`."""
        async_adapter = self._client._run(self._async.finetune(lora_name=lora_name, task_type=task_type, **kwargs))
        return Adapter(self, async_adapter)

    def evaluate(self, *, task_type: str, lora_name: str = "zero_adapter", **kwargs: Any) -> Any:
        """Evaluate a model adapter against ground-truth labels. See `AsyncSession.evaluate`."""
        return self._client._run(self._async.evaluate(lora_name=lora_name, task_type=task_type, **kwargs))

    def deploy(self, *, lora_name: str, task_type: str) -> Any:
        """Deploy a LoRA adapter as a serving endpoint. See `AsyncSession.deploy`."""
        return self._client._run(self._async.deploy(lora_name=lora_name, task_type=task_type))

    def predict(self, input_data: str | Path | None = None, **kwargs: Any) -> Any:
        """Run real-time single-item prediction (1 credit). See `AsyncSession.predict`."""
        return self._client._run(self._async.predict(input_data, **kwargs))

    def get_gallery_data(self, **kwargs: Any) -> Any:
        """Inspect dataset samples and model predictions as JSON. See `AsyncSession.get_gallery_data`."""
        return self._client._run(self._async.get_gallery_data(**kwargs))

    def index_kb(self, **kwargs: Any) -> Any:
        """Index uploaded session documents into the RAG Knowledge Base. See `AsyncSession.index_kb`."""
        return self._client._run(self._async.index_kb(**kwargs))

    def search_kb(self, query: str, *, top_k: int = 5) -> Any:
        """Search the session RAG Knowledge Base. See `AsyncSession.search_kb`."""
        return self._client._run(self._async.search_kb(query, top_k=top_k))

    def generate_text_dataset(self, topic: str, *, count: int = 20, **extra: Any) -> Any:
        """Synthetically generate single-turn text SFT pairs. See `AsyncSession.generate_text_dataset`."""
        return self._client._run(self._async.generate_text_dataset(topic, count=count, **extra))

    def generate_dataset_from_docs(self, *, count: int = 20, style: str = "qa", **extra: Any) -> Any:
        """Generate grounded text SFT pairs from uploaded docs. See `AsyncSession.generate_dataset_from_docs`."""
        return self._client._run(self._async.generate_dataset_from_docs(count=count, style=style, **extra))

    def get_job_status(self, job_id: str) -> dict[str, Any]:
        """Get status and metrics of a background job. See `AsyncSession.get_job_status`."""
        return self._client._run(self._async.get_job_status(job_id))

    def wait_for_job(self, job_id: str, **kwargs: Any) -> dict[str, Any]:
        """Poll `get_job_status` until completed or failed. See `AsyncSession.wait_for_job`."""
        return self._client._run(self._async.wait_for_job(job_id, **kwargs))
