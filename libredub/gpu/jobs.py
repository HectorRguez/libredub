"""Stateful HTTP job management for zero-CLI Docker/Vast.ai agent workflows (`/v1/jobs/*`).

Runs `run_prepare_stage`, `run_voice_stage`, and `run_render_stage` directly in-process against the
loaded `LibreDubWorker` so callers only need `curl` and upload the source video once, as raw binary.
"""

from __future__ import annotations

import contextlib
import itertools
import json
import mimetypes
import os
import re
import shutil
import threading
import traceback
import uuid
from email.parser import BytesHeaderParser
from email.policy import default as email_default_policy
from pathlib import Path
from typing import Any, Callable, Iterator

from libredub.common.script_vtt import DubScriptPlan, parse_dub_script_vtt
from libredub.config import Settings
from libredub.gpu.client import GPUClient
from libredub.stage3_voice.anchors import infer_speaker_gender
from libredub.stages import FaceOverridesError, describe_unclear_faces, run_prepare_stage, run_render_stage, run_voice_stage

_JOB_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
_SAFE_FILENAME_RE = re.compile(r"[^A-Za-z0-9._-]+")

_EXTRA_MIME: dict[str, str] = {
    ".wav": "audio/wav",
    ".flac": "audio/flac",
    ".json": "application/json; charset=utf-8",
    ".vtt": "text/vtt; charset=utf-8",
    ".srt": "text/plain; charset=utf-8",
    ".txt": "text/plain; charset=utf-8",
    ".xml": "application/xml; charset=utf-8",
    ".otio": "application/json; charset=utf-8",
    ".otioz": "application/octet-stream",
}


class JobError(Exception):
    def __init__(self, status: int, message: str) -> None:
        super().__init__(message)
        self.status = int(status)
        self.message = str(message)


def error_reply(exc: Exception) -> tuple[int, str]:
    """HTTP status and message for a failed request. Prints the traceback when the caller is not to blame."""
    if isinstance(exc, JobError):
        return exc.status, exc.message
    if isinstance(exc, (json.JSONDecodeError, UnicodeDecodeError)):
        return 400, f"Invalid JSON: {exc}"
    traceback.print_exception(exc)
    return 500, f"{type(exc).__name__}: {exc}"


def validate_job_id(job_id: Any) -> str:
    """Job ids name a directory on the worker, so only plain names are allowed."""
    jid = str(job_id or "").strip()
    if not _JOB_ID_RE.match(jid):
        raise JobError(400, f"Invalid job_id: {job_id!r}")
    return jid


def parse_bool_flag(val: Any, default: bool = False) -> bool:
    if val is None or val == "":
        return default
    if isinstance(val, bool):
        return val
    return str(val).strip().lower() in ("1", "true", "yes", "on")


def sanitize_filename(name: str | None, default: str = "input.mp4") -> str:
    raw = Path(str(name or "")).name.strip()
    cleaned = _SAFE_FILENAME_RE.sub("_", raw).strip("._")
    if not cleaned:
        return default
    if "." not in cleaned and "." in default:
        cleaned += Path(default).suffix
    return cleaned[:120]


def parse_multipart_form(
    content_type: str, chunks: Iterator[bytes], upload_dir: Path
) -> tuple[dict[str, str], dict[str, tuple[str, Path]]]:
    """Parse a streamed `multipart/form-data` body into `(fields, files)`; files are written into `upload_dir`."""
    parse_headers = BytesHeaderParser(policy=email_default_policy).parsebytes
    boundary = parse_headers(f"Content-Type: {content_type}".encode("utf-8")).get_boundary()
    if not boundary:
        raise JobError(400, "Malformed multipart/form-data payload")
    delimiter = b"\r\n--" + boundary.encode("utf-8")
    buf = bytearray(b"\r\n")  # the first delimiter has no line break of its own

    def read_until(marker: bytes) -> Iterator[bytes]:
        while (end := buf.find(marker)) < 0:
            # Keep a tail that may hold the start of a marker split across two chunks.
            yield buf[: 1 - len(marker)]
            del buf[: 1 - len(marker)]
            chunk = next(chunks, None)
            if chunk is None:
                raise JobError(400, "Malformed multipart/form-data payload")
            buf.extend(chunk)
        yield buf[:end]
        del buf[: end + len(marker)]

    fields: dict[str, str] = {}
    files: dict[str, tuple[str, Path]] = {}
    b"".join(read_until(delimiter))
    for index in itertools.count():
        while len(buf) < 2:
            buf.extend(next(chunks, b"--"))
        if buf.startswith(b"--"):
            return fields, files
        part = parse_headers(b"".join(read_until(b"\r\n\r\n")).lstrip())
        encoding = part.get("Content-Transfer-Encoding", "").lower()
        if encoding in ("base64", "quoted-printable"):
            raise JobError(400, f"Unsupported Content-Transfer-Encoding in multipart form: {encoding}")
        name = part.get_param("name", "", header="content-disposition")
        filename = part.get_filename()
        if filename is None:
            fields[name] = b"".join(read_until(delimiter)).decode("utf-8", errors="replace").strip()
        else:
            path = upload_dir / f"part{index}"
            with path.open("wb") as fh:
                fh.writelines(read_until(delimiter))
            files[name] = (filename, path)


def guess_content_type(path: Path) -> str:
    ext = path.suffix.lower()
    if ext in _EXTRA_MIME:
        return _EXTRA_MIME[ext]
    guessed, _ = mimetypes.guess_type(str(path))
    return guessed or "application/octet-stream"


def _describe_script(plan: DubScriptPlan) -> dict[str, Any]:
    speakers = dict.fromkeys(seg.speaker_id for seg in plan.segments)
    return {
        "source_lang": plan.source_lang,
        "target_lang": plan.target_lang,
        "accent": plan.accent,
        "speakers": [
            {
                "speaker_id": spk,
                "voice": plan.speaker_casting.get(spk, ""),
                "visual": plan.speaker_visuals.get(spk, ""),
                "gender": infer_speaker_gender(plan.speaker_casting.get(spk, ""), plan.speaker_visuals.get(spk, "")),
                "ref": plan.speaker_ref_windows.get(spk, []),
            }
            for spk in speakers
        ],
        "lines": [
            {
                "start_s": seg.start,
                "end_s": seg.end,
                "speaker_id": seg.speaker_id,
                "source": seg.text,
                "text": seg.translated_text,
                "style": seg.delivery_style,
                "energy_db": seg.energy_offset_db,
            }
            for seg in plan.segments
        ],
    }


class JobStore:
    """Manages on-disk stateful job workspaces under `root_dir` (`/tmp/libredub_jobs`)."""

    def __init__(self, root_dir: Path | None = None) -> None:
        default_root = Path(os.environ.get("LIBREDUB_JOBS_DIR") or "/tmp/libredub_jobs")
        self.root_dir = (root_dir or default_root).resolve()
        self.root_dir.mkdir(parents=True, exist_ok=True)
        self._busy: dict[str, str] = {}  # job id -> the step that runs
        self._busy_lock = threading.Lock()
        self._failed: dict[str, dict[str, str]] = {}  # job id -> the step that failed last, and why

    @contextlib.contextmanager
    def exclusive(self, job_id: str, step: str) -> Iterator[None]:
        """Refuse a second request for a job while one runs: both would write the same files."""
        jid = validate_job_id(job_id)
        self._claim(jid, step)
        try:
            yield
        finally:
            del self._busy[jid]

    def _claim(self, jid: str, step: str) -> None:
        with self._busy_lock:
            if jid in self._busy:
                raise JobError(409, f"Job {jid} is still running an earlier request; try again when it has finished")
            self._busy[jid] = step

    def run_step(
        self, job_id: str, step: str, work: Callable[[], dict[str, Any]], *, background: bool = False
    ) -> dict[str, Any]:
        """Run one step of a job. In the background it returns at once, and `describe_job` tells how the step goes."""
        self._job_dir(job_id)
        jid = validate_job_id(job_id)
        self._claim(jid, step)
        self._failed.pop(jid, None)

        def run() -> dict[str, Any]:
            try:
                return work()
            except Exception as exc:
                if not background:
                    raise
                self._failed[jid] = {"step": step, "error": error_reply(exc)[1]}
                return {}
            finally:
                del self._busy[jid]

        if not background:
            return run()
        threading.Thread(target=run, daemon=True).start()
        return {"ok": True, "job_id": jid, "state": step}

    def _job_dir(self, job_id: str) -> Path:
        jid = validate_job_id(job_id)
        jdir = self.root_dir / jid
        if not jdir.is_dir():
            raise JobError(404, f"Unknown job_id: {jid}")
        return jdir

    def _job_meta_path(self, jdir: Path) -> Path:
        return jdir / "job.json"

    def _load_source_video(self, jdir: Path) -> Path:
        meta_p = self._job_meta_path(jdir)
        if not meta_p.is_file():
            raise JobError(404, f"Job metadata missing for {jdir.name}")
        meta = json.loads(meta_p.read_text(encoding="utf-8"))
        src = Path(str(meta.get("source_video") or "")).resolve()
        if not src.is_relative_to(jdir.resolve()) or not src.is_file():
            raise JobError(404, f"Source video missing for job {jdir.name}")
        return src

    def _file_urls(self, job_id: str, work_dir: Path, paths: dict[str, str | Path | None]) -> dict[str, str]:
        """Download URLs for the paths that exist inside `work_dir`."""
        w = work_dir.resolve()
        urls: dict[str, str] = {}
        for key, path in paths.items():
            p = Path(path).resolve() if path else None
            if p and p.is_file() and p.is_relative_to(w):
                urls[key] = f"/v1/jobs/{job_id}/files/{p.relative_to(w).as_posix()}"
        return urls

    def allocate_job(self, filename: str | None = None) -> tuple[str, Path, Path, Path]:
        """Create a fresh job directory and return `(job_id, job_dir, source_video_path, work_dir)`."""
        job_id = f"job_{uuid.uuid4().hex[:12]}"
        jdir = self.root_dir / job_id
        input_dir = jdir / "input"
        work_dir = jdir / "work"
        input_dir.mkdir(parents=True, exist_ok=True)
        work_dir.mkdir(parents=True, exist_ok=True)
        src_path = input_dir / sanitize_filename(filename, default="input.mp4")
        return job_id, jdir, src_path, work_dir

    def run_prepare(
        self,
        worker: Any,
        *,
        job_id: str,
        job_dir: Path,
        source_video: Path,
        work_dir: Path,
        source_lang: str = "",
        with_whisper: bool = False,
    ) -> dict[str, Any]:
        if not source_video.is_file() or source_video.stat().st_size == 0:
            raise JobError(400, "Empty video upload")
        self._job_meta_path(job_dir).write_text(
            json.dumps({"job_id": job_id, "source_video": str(source_video.resolve())}, indent=2),
            encoding="utf-8",
        )
        cfg = Settings.from_env()
        gpu = GPUClient(_worker=worker, backend_name="local_gpu")
        res = run_prepare_stage(
            source_video,
            work_dir,
            cfg,
            job_id=job_id,
            source_lang=source_lang,
            with_whisper=with_whisper,
            gpu_client=gpu,
        )
        paths = {
            "proxy_mp4": res.get("proxy_mp4"),
            "contact_sheet_jpg": res.get("contact_sheet_jpg"),
            "transcript_json": res.get("transcript_json"),
        }
        return {
            "ok": True,
            "job_id": job_id,
            "duration_s": res["duration_s"],
            "prepare_s": res["prepare_s"],
            "shots": res["shots"],
            "shot_boundaries": res["shot_boundaries"],
            "speech_windows": res["speech_windows"],
            "untranscribed_vocal_tails": res["untranscribed_vocal_tails"],
            "files": self._file_urls(job_id, work_dir, paths),
        }

    def run_voice(
        self,
        worker: Any,
        *,
        job_id: str,
        script_vtt_bytes: bytes,
    ) -> dict[str, Any]:
        if not script_vtt_bytes or not script_vtt_bytes.strip():
            raise JobError(400, "Empty dub_script.vtt payload")
        jdir = self._job_dir(job_id)
        src_video = self._load_source_video(jdir)
        work_dir = jdir / "work"
        script_path = work_dir / "dub_script.vtt"
        script_path.write_bytes(script_vtt_bytes)

        cfg = Settings.from_env()
        gpu = GPUClient(_worker=worker, backend_name="local_gpu")
        try:
            res = run_voice_stage(src_video, script_path, work_dir, cfg, gpu_client=gpu)
        except ValueError as exc:
            raise JobError(400, str(exc)) from exc

        paths = {
            "dubbed_audio_wav": res.get("dubbed_audio_wav"),
            "timing_report_json": res.get("timing_report_json"),
            "ambiguous_shots_jpg": res.get("ambiguous_shots_jpg"),
            "ambiguous_shots_json": res.get("ambiguous_shots_json"),
        }
        return {
            "ok": True,
            "job_id": job_id,
            "voice_s": res["voice_s"],
            "anchor_model": res["anchor_model"],
            "gpu_cost_usd": res["gpu_cost_usd"],
            "flagged_timing_count": res["flagged_timing_count"],
            "ambiguous_shots_count": res["ambiguous_shots_count"],
            "faces_page": f"/#{job_id}",
            "files": self._file_urls(job_id, work_dir, paths),
        }

    def _state(self, jdir: Path) -> str:
        """How far a job is that runs no step: "new", "prepared", "voiced" or "rendered"."""
        work_dir = jdir / "work"
        voices, final = work_dir / "voice" / "voice_state.json", work_dir / "final_dubbed.mp4"
        if voices.is_file():
            # Voices made after the last render are not in that video.
            is_rendered = final.is_file() and final.stat().st_mtime >= voices.stat().st_mtime
            return "rendered" if is_rendered else "voiced"
        return "prepared" if (work_dir / "prepare" / "state.json").is_file() else "new"

    def list_jobs(self) -> list[dict[str, Any]]:
        """Every job, newest first."""
        found: list[tuple[float, dict[str, Any]]] = []
        for meta_p in self.root_dir.glob("*/job.json"):
            with contextlib.suppress(OSError, ValueError):  # deleted or still being written
                video = Path(json.loads(meta_p.read_text(encoding="utf-8"))["source_video"]).name
                created = meta_p.stat().st_mtime
                state = self._busy.get(meta_p.parent.name) or self._state(meta_p.parent)
                found.append((created, {"job_id": meta_p.parent.name, "video": video, "created_at": round(created), "state": state}))
        return [job for _, job in sorted(found, key=lambda item: item[0], reverse=True)]

    def describe_job(self, job_id: str) -> dict[str, Any]:
        """The step that runs or how far a job is, and all that the page needs to edit its script."""
        jid = validate_job_id(job_id)
        running = self._busy.get(jid)  # read first: a step tells why it failed before it stops running
        failed = None if running else self._failed.get(jid)
        if running == "prepare":  # there is nothing to describe yet, and a failure deletes the job
            return {"ok": True, "job_id": jid, "state": running, "failed": None, "script": None, "files": {}}
        try:
            jdir = self._job_dir(jid)
        except JobError as exc:
            # A failed prepare deletes its job, so this is where its caller finds out why.
            if failed:
                raise JobError(404, failed["error"]) from exc
            raise
        work_dir = jdir / "work"
        state = running or self._state(jdir)
        prepared: dict[str, Any] = {}
        script: dict[str, Any] | None = None
        if (state_p := work_dir / "prepare" / "state.json").is_file():
            prepared = json.loads(state_p.read_text(encoding="utf-8"))
            with contextlib.suppress(OSError, ValueError):  # none yet, or one that the voice step refused
                script = _describe_script(parse_dub_script_vtt(work_dir / "dub_script.vtt"))
        paths = {
            "proxy_mp4": work_dir / "prepare" / "proxy.mp4",
            "transcript_json": work_dir / "prepare" / "transcript.json",
            "timing_report_json": work_dir / "voice" / "timing_report.json",
            "dubbed_audio_wav": work_dir / "dubbed_audio.wav",
            "final_dubbed_mp4": work_dir / "final_dubbed.mp4" if state == "rendered" else None,
        }
        return {
            "ok": True,
            "job_id": jid,
            "state": state,
            "failed": failed,
            "duration_s": prepared.get("duration_s"),
            "speech_windows": prepared.get("speech_windows"),
            "script": script,
            "files": self._file_urls(jid, work_dir, paths),
        }

    def describe_faces(self, job_id: str) -> dict[str, Any]:
        """The unclear shots of a job, for the page where a person picks who speaks."""
        work_dir = self._job_dir(job_id) / "work"
        try:
            faces = describe_unclear_faces(work_dir)
        except FileNotFoundError as exc:
            raise JobError(409, f"Job {job_id} has no voices yet: post its script to /v1/jobs/{job_id}/voice first") from exc
        files = self._file_urls(job_id, work_dir, {"proxy_mp4": work_dir / "prepare" / "proxy.mp4"})
        return {"ok": True, "job_id": job_id, **faces, "files": files}

    def run_render(
        self,
        worker: Any,
        *,
        job_id: str,
        face_overrides_obj: dict[str, Any] | list[Any] | None = None,
        nle_bundle: bool = False,
        enable_subtitles: bool = True,
        burn_subtitles: bool = False,
    ) -> dict[str, Any]:
        jdir = self._job_dir(job_id)
        src_video = self._load_source_video(jdir)
        work_dir = jdir / "work"
        ov_path = work_dir / "face_overrides.json"
        saved_overrides = ov_path.read_bytes() if ov_path.exists() else None
        if face_overrides_obj is not None:
            ov_path.write_text(json.dumps(face_overrides_obj, ensure_ascii=False, indent=2), encoding="utf-8")

        cfg = Settings.from_env()
        gpu = GPUClient(_worker=worker, backend_name="local_gpu")
        try:
            res = run_render_stage(
                src_video,
                work_dir,
                cfg,
                face_overrides_path=ov_path if face_overrides_obj is not None else None,
                nle_bundle=nle_bundle,
                enable_subtitles=enable_subtitles,
                burn_subtitles=burn_subtitles,
                gpu_client=gpu,
            )
        except (FileNotFoundError, FaceOverridesError) as exc:
            # Later voice and render calls use this file, so refused overrides must not replace good ones.
            ov_path.unlink(missing_ok=True)
            if saved_overrides is not None:
                ov_path.write_bytes(saved_overrides)
            raise JobError(400, str(exc)) from exc

        paths = {
            "final_dubbed_mp4": res.get("final_dubbed_mp4"),
            "metrics_json": work_dir / "metrics.json",
        }
        if nle_bundle:
            nle_dir = work_dir / "nle_bundle"
            paths["timeline_otioz"] = nle_dir / "timeline.otioz"
            paths["timeline_otio"] = nle_dir / "timeline.otio"
            paths["timeline_fcp7_xml"] = nle_dir / "timeline_fcp7.xml"
        return {
            "ok": True,
            "job_id": job_id,
            "render_s": res["render_s"],
            "costs_usd": res["costs_usd"],
            "usd_per_min": res["usd_per_min"],
            "files": self._file_urls(job_id, work_dir, paths),
        }

    def resolve_artifact(self, job_id: str, relpath: str) -> Path:
        """Strictly resolve `relpath` inside `<job_dir>/work`, blocking any traversal or symlink escape."""
        jdir = self._job_dir(job_id)
        work_root = (jdir / "work").resolve()
        raw = str(relpath or "")
        if not raw or "\x00" in raw or raw.startswith("/") or "\\" in raw:
            raise JobError(400, f"Invalid artifact path: {relpath!r}")
        parts = [p for p in raw.split("/") if p]
        if not parts or any(p in (".", "..") for p in parts):
            raise JobError(400, f"Invalid artifact path: {relpath!r}")
        candidate = (work_root / Path(*parts)).resolve()
        if not candidate.is_relative_to(work_root):
            raise JobError(403, "Path traversal denied")
        if not candidate.is_file():
            raise JobError(404, f"Artifact not found: {relpath}")
        return candidate

    def delete_job(self, worker: Any, job_id: str) -> dict[str, Any]:
        jdir = self._job_dir(job_id)
        worker.cleanup_job(job_id)  # the worker keeps its own copy of the video until a render finishes
        shutil.rmtree(jdir)
        return {"ok": True, "job_id": job_id, "deleted": True}
