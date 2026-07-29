import atexit
import multiprocessing as mp
import os
from PIL import Image
import numpy as np
import traceback

# Global queue + pending-task counter for image saving tasks.
# NOTE: despite being consulted by MemoryGovernor as a "SHM" estimate, this is
# plain multiprocessing IPC (pickled buffers over a queue), not shared memory.
_save_queue = None
_saver_process = None
_pending_count = None


def _saver_worker(save_queue, pending_count):
    """
    Worker process that handles the actual image saving.
    Runs in a separate process to avoid GIL and memory overhead in the main process.
    """
    print("[AsyncSaver] Background worker started.")
    while True:
        task = save_queue.get()
        if task is None:
            break

        try:
            # task is a dict: {'buffer': ndarray, 'path': str, 'params': dict, 'info': str}
            buffer = task.get('buffer')
            path = task.get('path')
            params = task.get('params', {})
            info = task.get('info')

            image = Image.fromarray(buffer)

            # Imported lazily: this runs in a spawned child process, so
            # modules.images (and everything it pulls in) is only needed here.
            from modules.images import _atomically_save_image, export_side_files

            fullfn_without_extension, extension = os.path.splitext(path)
            replace_action = params.get('replace_action', 'Replace')
            # Side files (4chan JPG, .txt) are written at their own derived
            # paths and never went through the main file's collision
            # reservation, so they need the real user setting -- not the
            # (possibly forced-"Replace") value used for the main file --
            # to get their own collision check. Falls back to replace_action
            # for callers that don't distinguish the two (e.g. older params).
            side_files_replace_action = params.get('side_files_replace_action', replace_action)
            existing_pnginfo = params.get('existing_pnginfo')
            pnginfo_section_name = params.get('pnginfo_section_name', 'parameters')

            fullfn_without_extension = _atomically_save_image(
                image, info, fullfn_without_extension, extension,
                existing_pnginfo, pnginfo_section_name, replace_action,
            )

            export_side_files(
                image, info, fullfn_without_extension, extension,
                save_txt=params.get('save_txt', False),
                export_for_4chan=params.get('export_for_4chan', False),
                target_side_length=params.get('target_side_length', 0),
                img_downscale_threshold=params.get('img_downscale_threshold', 0),
                existing_pnginfo=existing_pnginfo,
                pnginfo_section_name=pnginfo_section_name,
                replace_action=side_files_replace_action,
            )
        except Exception as e:
            print(f"[AsyncSaver] Error in background worker: {e}")
            traceback.print_exc()
        finally:
            with pending_count.get_lock():
                pending_count.value = max(0, pending_count.value - 1)
            save_queue.task_done()


def init_async_saver():
    global _save_queue, _saver_process, _pending_count
    if _save_queue is None:
        _save_queue = mp.JoinableQueue()
        _pending_count = mp.Value('i', 0)
        _saver_process = mp.Process(target=_saver_worker, args=(_save_queue, _pending_count), daemon=True)
        _saver_process.start()
        atexit.register(shutdown_async_saver)


def save_image_async(image, path, info=None, params=None):
    """
    Queues an image for asynchronous saving.
    Immediately converts PIL image to numpy array to free memory in main process.
    """
    init_async_saver()

    if params is None:
        params = {}

    # Convert PIL to Numpy
    buffer = np.array(image).copy()

    task = {
        'buffer': buffer,
        'path': path,
        'info': info,
        'params': params
    }

    with _pending_count.get_lock():
        _pending_count.value += 1
    _save_queue.put(task)


def get_pending_save_count() -> int:
    """Number of images queued or in-flight in the background saver."""
    if _pending_count is None:
        return 0
    return _pending_count.value


def wait_for_saves():
    """Wait for all pending save tasks to complete."""
    if _save_queue is not None:
        _save_queue.join()


def shutdown_async_saver():
    """Flush and stop the background saver process. Safe to call multiple times."""
    global _save_queue, _saver_process
    if _save_queue is None:
        return
    wait_for_saves()
    _save_queue.put(None)
    if _saver_process is not None:
        _saver_process.join(timeout=5)
    _save_queue = None
    _saver_process = None
