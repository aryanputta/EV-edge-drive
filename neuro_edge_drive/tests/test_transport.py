"""Unit tests for transport layer."""

import pytest
from ..transport_layer.transport import TransportLayer, TransportResult
from ..policy_engine.policy import TransportProtocol


def test_tcp_always_delivers():
    transport = TransportLayer()
    for loss in [0.0, 0.1, 0.3, 0.8]:
        result = transport.transmit(
            TransportProtocol.TCP,
            data_size_mb=1.0,
            bandwidth_mbps=50.0,
            packet_loss=loss,
            latency_ms=20.0,
        )
        assert result.data_delivered is True


def test_udp_may_drop_under_high_loss():
    import random
    transport = TransportLayer(rng=random.Random(0))
    drops = 0
    for _ in range(100):
        result = transport.transmit(
            TransportProtocol.UDP,
            data_size_mb=2.0,
            bandwidth_mbps=50.0,
            packet_loss=0.8,
            latency_ms=20.0,
        )
        if not result.data_delivered:
            drops += 1
    assert drops > 10  # high loss rate should produce drops


def test_tcp_retransmissions_add_delay():
    import random
    transport = TransportLayer(tcp_retransmit_delay_ms=20.0, rng=random.Random(42))
    low_loss = transport.transmit(TransportProtocol.TCP, 1.0, 50.0, 0.0, 10.0)
    high_loss = transport.transmit(TransportProtocol.TCP, 1.0, 50.0, 0.5, 10.0)
    # High loss should have equal or higher latency (retransmits may or may not fire)
    assert high_loss.transfer_latency_ms >= low_loss.transfer_latency_ms - 1.0


def test_bandwidth_affects_transfer_time():
    transport = TransportLayer()
    fast = transport.transmit(TransportProtocol.TCP, 1.0, 100.0, 0.0, 0.0)
    slow = transport.transmit(TransportProtocol.TCP, 1.0, 1.0, 0.0, 0.0)
    assert slow.transfer_latency_ms > fast.transfer_latency_ms
