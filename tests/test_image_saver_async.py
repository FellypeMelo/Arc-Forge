import multiprocessing as mp

import numpy as np
import pytest
from PIL import Image

from modules import image_saver_async as async_saver


class _FakeQueue:
    def __init__(self):
        self.items = []
        self.joined = False
        self.task_done_count = 0

    def put(self, item):
        self.items.append(item)

    def join(self):
        self.joined = True

    def task_done(self):
        self.task_done_count += 1


class _FakeProcess:
    def __init__(self, target=None, args=(), daemon=False):
        self.target = target
        self.args = args
        self.daemon = daemon
        self.started = False
        self.joined_timeout = None

    def start(self):
        self.started = True

    def join(self, timeout=None):
        self.joined_timeout = timeout


@pytest.fixture(autouse=True)
def _reset_async_saver_globals(monkeypatch):
    """Each test gets a clean slate; avoids one test's fake queue/process leaking into the next."""
    monkeypatch.setattr(async_saver, "_save_queue", None)
    monkeypatch.setattr(async_saver, "_saver_process", None)
    monkeypatch.setattr(async_saver, "_pending_count", None)
    monkeypatch.setattr(mp, "JoinableQueue", _FakeQueue)
    monkeypatch.setattr(mp, "Process", _FakeProcess)
    monkeypatch.setattr(async_saver.atexit, "register", lambda fn: None)
    yield


def test_get_pending_save_count_is_zero_before_init():
    assert async_saver.get_pending_save_count() == 0


def test_save_image_async_increments_pending_count():
    image = Image.fromarray(np.zeros((4, 4, 3), dtype=np.uint8))

    async_saver.save_image_async(image, "out.png", info="prompt", params={})

    assert async_saver.get_pending_save_count() == 1
    assert len(async_saver._save_queue.items) == 1


def test_save_image_async_queues_task_dict_with_expected_keys():
    image = Image.fromarray(np.zeros((2, 2, 3), dtype=np.uint8))

    async_saver.save_image_async(image, "out.png", info="prompt", params={"save_txt": True})

    task = async_saver._save_queue.items[0]
    assert task["path"] == "out.png"
    assert task["info"] == "prompt"
    assert task["params"] == {"save_txt": True}
    assert isinstance(task["buffer"], np.ndarray)


def test_worker_decrements_pending_count_on_completion(monkeypatch):
    # Exercise the real _saver_worker loop (not the process spawn) against a
    # fake queue, to verify the pending counter is always released -- even
    # when the save itself raises -- so it can't drift upward forever.
    # _saver_worker imports modules.images, which transitively pulls in the
    # full sampler/scheduler stack (k_diffusion, scipy, ...) -- skip rather
    # than fail on a dev environment that hasn't installed the entire app's
    # dependencies (unrelated to the logic this test actually verifies).
    pytest.importorskip("modules.images")

    queue = _FakeQueue()
    pending = mp.Value('i', 2)

    calls = {"count": 0}

    def _boom(*args, **kwargs):
        calls["count"] += 1
        raise RuntimeError("simulated save failure")

    monkeypatch.setattr("modules.images._atomically_save_image", _boom, raising=False)

    task = {"buffer": np.zeros((2, 2, 3), dtype=np.uint8), "path": "x.png", "info": None, "params": {}}

    # Drive one task through manually (get() would normally block on a real queue).
    sequence = [task, None]

    def fake_get():
        return sequence.pop(0)

    queue.get = fake_get

    async_saver._saver_worker(queue, pending)

    assert calls["count"] == 1
    assert pending.value == 1  # decremented despite the save raising


def test_shutdown_is_a_safe_noop_when_never_initialized():
    async_saver.shutdown_async_saver()  # must not raise
    assert async_saver.get_pending_save_count() == 0


def test_shutdown_flushes_joins_and_signals_worker_stop():
    async_saver.init_async_saver()
    fake_queue = async_saver._save_queue
    fake_process = async_saver._saver_process

    async_saver.shutdown_async_saver()

    assert fake_queue.joined is True  # wait_for_saves() was called before signalling stop
    assert fake_queue.items[-1] is None  # sentinel sent to stop the worker loop
    assert fake_process.joined_timeout == 5
    assert async_saver._save_queue is None
