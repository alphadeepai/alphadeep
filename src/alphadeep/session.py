"""Session-scoped workflow helpers for AlphaDeep (sync and async, context-manager compatible)."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

from typing_extensions import Self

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
        batch_size: int = 50,
    ) -> dict[str, Any]:
        """Upload local files or directories via `POST /api/v1/sessions/{id}/upload`."""
        files = _expand_upload_paths(paths)
        return await self._client.upload_multipart(self.id, files, batch_size=batch_size)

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
        """Import images or text rows from Hugging Face into this session."""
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
        """Copy one of AlphaDeep's built-in sample datasets into this session."""
        return await self.call_tool("use_public_dataset", dataset_name=dataset_name)

    async def list_files(self) -> Any:
        """List files and annotations currently stored in this session."""
        return await self.call_tool("list_session_files")

    async def audit(self, task_type: str | None = None) -> Any:
        """Audit dataset completeness, class balance, and annotation integrity."""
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
        """Configure a deterministic train/holdout split."""
        args: dict[str, Any] = {"method": method, "seed": seed}
        if ratio is not None:
            args["ratio"] = ratio
        if pattern is not None:
            args["pattern"] = pattern
        return await self.call_tool("holdout_dataset", **args)

    async def export(self, format: str = "alphadeep-label", task_type: str | None = None) -> Any:
        """Generate a dataset export download URL."""
        args: dict[str, Any] = {"format": format}
        if task_type is not None:
            args["task_type"] = task_type
        return await self.call_tool("export_dataset", **args)

    async def delete_files(self, **kwargs: Any) -> Any:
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
        return await self._dispatch_and_maybe_wait(
            "segmentation",
            {"classes": classes, "lora_name": lora_name, "target_set": target_set},
            wait=wait,
            timeout=timeout,
            on_progress=on_progress,
        )

    # --- Fine-Tuning, Evaluation, Deployment & Real-Time Prediction ---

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
    ) -> Any:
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
        return await self._dispatch_and_maybe_wait(
            "finetuning",
            args,
            wait=wait,
            timeout=timeout,
            on_progress=on_progress,
        )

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
        """Deploy a trained LoRA adapter as a serving endpoint."""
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
        """Run real-time single-item prediction on a local image, GCS path, or text prompt."""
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
        args: dict[str, Any] = {"filter_split": filter_split}
        if task_type is not None:
            args["task_type"] = task_type
        if job_id is not None:
            args["job_id"] = job_id
        return await self.call_tool("get_gallery_data", **args)

    # --- RAG & Synthetic Text Data ---

    async def index_kb(self, *, source_files: list[str] | None = None, chunk_size: int | None = None) -> Any:
        args: dict[str, Any] = {}
        if source_files is not None:
            args["source_files"] = source_files
        if chunk_size is not None:
            args["chunk_size"] = chunk_size
        return await self.call_tool("index_knowledge_base", **args)

    async def search_kb(self, query: str, *, top_k: int = 5) -> Any:
        return await self.call_tool("search_knowledge_base", query=query, top_k=top_k)

    async def generate_text_dataset(self, topic: str, *, count: int = 20, **extra: Any) -> Any:
        return await self.call_tool("generate_text_dataset", topic=topic, count=count, **extra)

    async def generate_dataset_from_docs(self, *, count: int = 20, style: str = "qa", **extra: Any) -> Any:
        return await self.call_tool("generate_dataset_from_docs", count=count, style=style, **extra)

    # --- Job Polling ---

    async def get_job_status(self, job_id: str) -> dict[str, Any]:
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
        return self._client._run(self._async.call_tool(name, **kwargs))

    def upload(self, paths: str | Path | Sequence[str | Path], *, batch_size: int = 50) -> dict[str, Any]:
        return self._client._run(self._async.upload(paths, batch_size=batch_size))

    def import_hf(self, dataset_id: str, **kwargs: Any) -> Any:
        return self._client._run(self._async.import_hf(dataset_id, **kwargs))

    def use_public_dataset(self, dataset_name: str) -> Any:
        return self._client._run(self._async.use_public_dataset(dataset_name))

    def list_files(self) -> Any:
        return self._client._run(self._async.list_files())

    def audit(self, task_type: str | None = None) -> Any:
        return self._client._run(self._async.audit(task_type=task_type))

    def holdout(self, **kwargs: Any) -> Any:
        return self._client._run(self._async.holdout(**kwargs))

    def export(self, format: str = "alphadeep-label", task_type: str | None = None) -> Any:
        return self._client._run(self._async.export(format=format, task_type=task_type))

    def delete_files(self, **kwargs: Any) -> Any:
        return self._client._run(self._async.delete_files(**kwargs))

    def detect(self, classes: list[str], **kwargs: Any) -> Any:
        return self._client._run(self._async.detect(classes, **kwargs))

    def classify(self, classes: list[str], **kwargs: Any) -> Any:
        return self._client._run(self._async.classify(classes, **kwargs))

    def ocr(self, **kwargs: Any) -> Any:
        return self._client._run(self._async.ocr(**kwargs))

    def caption(self, **kwargs: Any) -> Any:
        return self._client._run(self._async.caption(**kwargs))

    def segment(self, classes: list[str], **kwargs: Any) -> Any:
        return self._client._run(self._async.segment(classes, **kwargs))

    def finetune(self, *, lora_name: str, task_type: str, **kwargs: Any) -> Any:
        return self._client._run(self._async.finetune(lora_name=lora_name, task_type=task_type, **kwargs))

    def evaluate(self, *, task_type: str, lora_name: str = "zero_adapter", **kwargs: Any) -> Any:
        return self._client._run(self._async.evaluate(lora_name=lora_name, task_type=task_type, **kwargs))

    def deploy(self, *, lora_name: str, task_type: str) -> Any:
        return self._client._run(self._async.deploy(lora_name=lora_name, task_type=task_type))

    def predict(self, input_data: str | Path | None = None, **kwargs: Any) -> Any:
        return self._client._run(self._async.predict(input_data, **kwargs))

    def get_gallery_data(self, **kwargs: Any) -> Any:
        return self._client._run(self._async.get_gallery_data(**kwargs))

    def index_kb(self, **kwargs: Any) -> Any:
        return self._client._run(self._async.index_kb(**kwargs))

    def search_kb(self, query: str, *, top_k: int = 5) -> Any:
        return self._client._run(self._async.search_kb(query, top_k=top_k))

    def generate_text_dataset(self, topic: str, *, count: int = 20, **extra: Any) -> Any:
        return self._client._run(self._async.generate_text_dataset(topic, count=count, **extra))

    def generate_dataset_from_docs(self, *, count: int = 20, style: str = "qa", **extra: Any) -> Any:
        return self._client._run(self._async.generate_dataset_from_docs(count=count, style=style, **extra))

    def get_job_status(self, job_id: str) -> dict[str, Any]:
        return self._client._run(self._async.get_job_status(job_id))

    def wait_for_job(self, job_id: str, **kwargs: Any) -> dict[str, Any]:
        return self._client._run(self._async.wait_for_job(job_id, **kwargs))
