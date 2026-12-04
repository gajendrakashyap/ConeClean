import time
import numpy as np
import pytest

from core.openigtl_streamer import OpenIGTLinkStreamer


def test_openigtl_streamer_lifecycle():
    streamer = OpenIGTLinkStreamer(port=18949, device_name="TestStreamer")
    started = streamer.start()
    assert started is True
    assert streamer.is_streaming is True

    # Sending frame when no client is attached should not crash
    dummy_frame = np.zeros((480, 640, 3), dtype=np.uint8)
    sent = streamer.send_frame(dummy_frame)
    # PyIGTL send returns True even if buffer is queued or no client yet
    assert isinstance(sent, bool)

    streamer.stop()
    assert streamer.is_streaming is False
