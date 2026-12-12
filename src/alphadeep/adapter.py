"""Stateful Adapter / Model handles for AlphaDeep sessions (sync and async)."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .session import AsyncSession, ProgressCallback, Session


class AsyncAdapter:
    """Asynchronous handle bound to a specific `(session, lora_name, task_type)`.

    Returned by `await session.finetune(...)` or `session.adapter(lora_name, task_type)`.
    Supports dict-like access (`adapter["status"]`, `adapter.get("metadata")`) to the
    underlying job payload for seamless backwards compatibility.
    """

    def __init__(
        self,
        session: AsyncSession,
        lora_name: str,
        task_type: str,
        job: dict[str, Any] | None = None,
    ) -> None:
        self.session = session
        self.lora_name = lora_name
        self.task_type = task_type
        self.job: dict[str, Any] = job or {}

    @property
    def job_id(self) -> str | None:
        return self.job.get("id") or self.job.get("job_id")

    @property
    def status(self) -> str | None:
        return self.job.get("status")

    @property
    def metadata(self) -> dict[str, Any]:
        meta = self.job.get("metadata")
        return meta if isinstance(meta, dict) else {}

    @property
    def uri(self) -> str:
        return f"alphadeep://sessions/{self.session.id}/adapters/{self.lora_name}"

    def __getitem__(self, key: str) -> Any:
        return self.job[key]

    def get(self, key: str, default: Any = None) -> Any:
        return self.job.get(key, default)

    def __contains__(self, key: object) -> bool:
        return key in self.job

    def __iter__(self) -> Iterator[str]:
        return iter(self.job)

    def __repr__(self) -> str:
        return f"AsyncAdapter(lora_name={self.lora_name!r}, task_type={self.task_type!r}, session_id={self.session.id!r})"

    async def wait(
        self,
        *,
        timeout: int = 900,
        poll_interval: float = 3.0,
        on_progress: ProgressCallback | None = None,
    ) -> dict[str, Any]:
        """Wait for this adapter's training job to complete and refresh `self.job`."""
        if not self.job_id:
            return self.job
        self.job = await self.session.wait_for_job(
            self.job_id,
            timeout=timeout,
            poll_interval=poll_interval,
            on_progress=on_progress,
        )
        return self.job

    async def evaluate(
        self,
        *,
        target_set: str = "holdout",
        classes: list[str] | None = None,
        iou_threshold: float = 0.5,
        wait: bool = False,
        timeout: int = 600,
        on_progress: ProgressCallback | None = None,
    ) -> Any:
        """Evaluate this adapter on `target_set` without repeating `lora_name` or `task_type`."""
        return await self.session.evaluate(
            lora_name=self.lora_name,
            task_type=self.task_type,
            target_set=target_set,
            classes=classes,
            iou_threshold=iou_threshold,
            wait=wait,
            timeout=timeout,
            on_progress=on_progress,
        )

    async def deploy(self) -> Any:
        """Deploy this adapter as a serving endpoint."""
        return await self.session.deploy(lora_name=self.lora_name, task_type=self.task_type)

    async def predict(
        self,
        input_data: str | Path | None = None,
        *,
        classes: list[str] | None = None,
        messages: list[dict[str, str]] | None = None,
        system_prompt: str | None = None,
        temperature: float = 0.2,
        max_tokens: int = 256,
        use_rag: bool = False,
    ) -> Any:
        """Run real-time single-item prediction using this adapter."""
        return await self.session.predict(
            input_data,
            lora_name=self.lora_name,
            task_type=self.task_type,
            classes=classes,
            messages=messages,
            system_prompt=system_prompt,
            temperature=temperature,
            max_tokens=max_tokens,
            use_rag=use_rag,
        )

    async def detect(
        self,
        classes: list[str],
        *,
        target_set: str = "all",
        wait: bool = False,
        timeout: int = 300,
        on_progress: ProgressCallback | None = None,
    ) -> Any:
        """Run batch object detection across session images using this adapter."""
        return await self.session.detect(
            classes,
            lora_name=self.lora_name,
            target_set=target_set,
            wait=wait,
            timeout=timeout,
            on_progress=on_progress,
        )

    async def classify(
        self,
        classes: list[str],
        *,
        target_set: str = "all",
        wait: bool = False,
        timeout: int = 300,
        on_progress: ProgressCallback | None = None,
    ) -> Any:
        """Run batch image classification across session images using this adapter."""
        return await self.session.classify(
            classes,
            lora_name=self.lora_name,
            target_set=target_set,
            wait=wait,
            timeout=timeout,
            on_progress=on_progress,
        )

    async def segment(
        self,
        classes: list[str],
        *,
        target_set: str = "all",
        wait: bool = False,
        timeout: int = 300,
        on_progress: ProgressCallback | None = None,
    ) -> Any:
        """Run batch instance segmentation across session images using this adapter."""
        return await self.session.segment(
            classes,
            lora_name=self.lora_name,
            target_set=target_set,
            wait=wait,
            timeout=timeout,
            on_progress=on_progress,
        )

    async def ocr(
        self,
        *,
        target_set: str = "all",
        wait: bool = False,
        timeout: int = 300,
        on_progress: ProgressCallback | None = None,
    ) -> Any:
        """Run batch OCR across session images using this adapter."""
        return await self.session.ocr(
            lora_name=self.lora_name,
            target_set=target_set,
            wait=wait,
            timeout=timeout,
            on_progress=on_progress,
        )

    async def caption(
        self,
        *,
        target_set: str = "all",
        wait: bool = False,
        timeout: int = 300,
        on_progress: ProgressCallback | None = None,
    ) -> Any:
        """Run batch image captioning across session images using this adapter."""
        return await self.session.caption(
            lora_name=self.lora_name,
            target_set=target_set,
            wait=wait,
            timeout=timeout,
            on_progress=on_progress,
        )


class Adapter:
    """Synchronous handle bound to a specific `(session, lora_name, task_type)`.

    Returned by `session.finetune(...)` or `session.adapter(lora_name, task_type)`.
    """

    def __init__(self, session: Session, async_adapter: AsyncAdapter) -> None:
        self.session = session
        self._async = async_adapter
        self.lora_name = async_adapter.lora_name
        self.task_type = async_adapter.task_type

    @property
    def job(self) -> dict[str, Any]:
        return self._async.job

    @property
    def job_id(self) -> str | None:
        return self._async.job_id

    @property
    def status(self) -> str | None:
        return self._async.status

    @property
    def metadata(self) -> dict[str, Any]:
        return self._async.metadata

    @property
    def uri(self) -> str:
        return self._async.uri

    def __getitem__(self, key: str) -> Any:
        return self._async.job[key]

    def get(self, key: str, default: Any = None) -> Any:
        return self._async.job.get(key, default)

    def __contains__(self, key: object) -> bool:
        return key in self._async.job

    def __iter__(self) -> Iterator[str]:
        return iter(self._async.job)

    def __repr__(self) -> str:
        return f"Adapter(lora_name={self.lora_name!r}, task_type={self.task_type!r}, session_id={self.session.id!r})"

    def wait(self, **kwargs: Any) -> dict[str, Any]:
        """Wait for this adapter's training job to complete."""
        return self.session._client._run(self._async.wait(**kwargs))

    def evaluate(self, **kwargs: Any) -> Any:
        """Evaluate this adapter on `target_set` without repeating `lora_name` or `task_type`."""
        return self.session._client._run(self._async.evaluate(**kwargs))

    def deploy(self) -> Any:
        """Deploy this adapter as a serving endpoint."""
        return self.session._client._run(self._async.deploy())

    def predict(self, input_data: str | Path | None = None, **kwargs: Any) -> Any:
        """Run real-time single-item prediction using this adapter."""
        return self.session._client._run(self._async.predict(input_data, **kwargs))

    def detect(self, classes: list[str], **kwargs: Any) -> Any:
        """Run batch object detection across session images using this adapter."""
        return self.session._client._run(self._async.detect(classes, **kwargs))

    def classify(self, classes: list[str], **kwargs: Any) -> Any:
        """Run batch image classification across session images using this adapter."""
        return self.session._client._run(self._async.classify(classes, **kwargs))

    def segment(self, classes: list[str], **kwargs: Any) -> Any:
        """Run batch instance segmentation across session images using this adapter."""
        return self.session._client._run(self._async.segment(classes, **kwargs))

    def ocr(self, **kwargs: Any) -> Any:
        """Run batch OCR across session images using this adapter."""
        return self.session._client._run(self._async.ocr(**kwargs))

    def caption(self, **kwargs: Any) -> Any:
        """Run batch image captioning across session images using this adapter."""
        return self.session._client._run(self._async.caption(**kwargs))
