"""Local Windows folder dialog used by the browser-based UI."""

from __future__ import annotations

import platform
import json
from pathlib import Path
from threading import Lock

from pipeline.config import get_data_dir


class FolderPickerBusy(Exception):
    """A folder dialog is already open."""


class FolderPickerUnavailable(Exception):
    """The local desktop cannot show a folder dialog."""


_dialog_lock = Lock()


def _last_folder_file() -> Path:
    return get_data_dir() / "last_folder.json"


def _initial_folder(current_path: str | None) -> str | None:
    if current_path:
        candidate = Path(current_path).expanduser()
        if candidate.is_dir():
            return str(candidate.resolve())
    try:
        saved = json.loads(_last_folder_file().read_text(encoding="utf-8"))
        candidate = Path(saved["path"])
        return str(candidate.resolve()) if candidate.is_dir() else None
    except (OSError, ValueError, KeyError, TypeError):
        return None


def _open_native_dialog(initialdir: str | None = None) -> str | None:
    try:
        import tkinter as tk
        from tkinter import filedialog

        root = tk.Tk()
    except Exception as exc:
        raise FolderPickerUnavailable(f"Cannot open Windows folder dialog: {exc}") from exc

    try:
        root.withdraw()
        root.attributes("-topmost", True)
        root.update()
        options = {"parent": root, "mustexist": True}
        if initialdir:
            options["initialdir"] = initialdir
        selected = filedialog.askdirectory(**options)
        if not selected:
            return None
        path = Path(selected).resolve()
        if not path.is_dir():
            raise FolderPickerUnavailable("Selected folder no longer exists")
        return str(path)
    except FolderPickerUnavailable:
        raise
    except Exception as exc:
        raise FolderPickerUnavailable(f"Cannot open Windows folder dialog: {exc}") from exc
    finally:
        root.destroy()


def pick_folder(current_path: str | None = None) -> str | None:
    if platform.system() != "Windows":
        raise FolderPickerUnavailable("Folder dialog requires a Windows desktop")
    if not _dialog_lock.acquire(blocking=False):
        raise FolderPickerBusy()
    try:
        initialdir = _initial_folder(current_path)
        selected = _open_native_dialog(initialdir) if initialdir else _open_native_dialog()
        if selected is not None:
            path = _last_folder_file()
            temporary = path.with_suffix(".json.tmp")
            temporary.write_text(json.dumps({"path": selected}), encoding="utf-8")
            temporary.replace(path)
        return selected
    finally:
        _dialog_lock.release()
