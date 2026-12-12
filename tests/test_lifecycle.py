"""Exercise startup races without opening audio or sampling a GPU."""

import threading
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import MagicMock, patch

import pytest

from watt_a_beat.audio import DroneSynth
from watt_a_beat.cli import main
from watt_a_beat.gpu import GPUSampler


@pytest.mark.parametrize("device", ["audio", "gpu"])
@pytest.mark.parametrize("operation", ["start", "stop"])
def test_overlapping_startup(device: str, operation: str) -> None:
    entered = threading.Barrier(2, timeout=3)
    competing = threading.Barrier(2, timeout=3)
    resume = threading.Event()
    stream = MagicMock()
    sampler = GPUSampler(backend="apple")
    synth = DroneSynth(drums=False)
    owner = synth if device == "audio" else sampler

    def open_resource(**kwargs):
        entered.wait()
        assert resume.wait(3)
        return stream if device == "audio" else 50.0

    def compete():
        competing.wait()
        getattr(owner, operation)()

    with (
        patch("watt_a_beat.audio.sd.OutputStream", side_effect=open_resource) as audio,
        patch("watt_a_beat.gpu.sample_ioreg", side_effect=open_resource) as sample,
        patch.object(sampler, "_run", side_effect=threading.Event.wait) as worker,
        ThreadPoolExecutor(max_workers=2) as pool,
    ):
        try:
            first = pool.submit(owner.start)
            entered.wait()
            second = pool.submit(compete)
            competing.wait()
            assert owner._lifecycle.locked() and not second.done()
            resume.set()
            first.result(timeout=3)
            second.result(timeout=3)
            if operation == "stop":
                assert synth._stream is None and sampler._thread is None
        finally:
            resume.set()
            owner.stop()
        if device == "gpu":
            sample.assert_called_once()
            worker.assert_called_once()
        else:
            audio.assert_called_once()
            stream.start.assert_called_once()
            stream.close.assert_called_once()


def test_interrupt_before_worker_launch_exits_cleanly() -> None:
    with (
        patch("watt_a_beat.gpu.sample_ioreg", return_value=25),
        patch.object(threading.Thread, "start", side_effect=KeyboardInterrupt),
    ):
        assert main(["--backend", "apple", "--track", "hum", "--no-drums"]) == 130


def test_interrupted_worker_cannot_run_after_restart() -> None:
    sampler = GPUSampler(backend="apple")
    delayed = MagicMock(ident=123)
    delayed.start.side_effect = KeyboardInterrupt
    delayed.is_alive.return_value = False
    with (
        patch("watt_a_beat.gpu.sample_ioreg", return_value=25) as sample,
        patch("watt_a_beat.gpu.threading.Thread", side_effect=[delayed, MagicMock()]) as thread,
    ):
        with pytest.raises(KeyboardInterrupt):
            sampler.start()
        delayed.join.assert_not_called()
        launch = thread.call_args.kwargs
        sampler.start()
        assert launch["args"][0].is_set()
        assert not sampler._stop.is_set()
        sample.reset_mock()
        launch["target"](*launch["args"])
        sample.assert_not_called()
        sampler.stop()


def test_stream_is_owned_at_startup_interrupt() -> None:
    synth = DroneSynth(drums=False)
    stream = MagicMock()

    def interrupt():
        assert synth._stream is stream
        raise KeyboardInterrupt

    stream.start.side_effect = interrupt
    with patch("watt_a_beat.audio.sd.OutputStream", return_value=stream):
        with pytest.raises(KeyboardInterrupt):
            synth.start()
        synth.stop()
    stream.close.assert_called_once()
    assert synth._stream is None
