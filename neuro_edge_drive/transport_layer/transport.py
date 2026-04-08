"""
Transport layer simulation.

Models the effect of TCP vs UDP on task delivery latency:

TCP:
- Reliable delivery (no data loss)
- Retransmission delay added when packet_loss > 0
- Congestion window reduces effective throughput under high loss

UDP:
- No retransmission overhead
- Tasks may be "dropped" when packet_loss causes frame loss
- Lower baseline latency overhead

Both protocols measure effective data transfer time based on
payload size and available bandwidth.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Optional

from ..policy_engine.policy import TransportProtocol


@dataclass
class TransportResult:
    protocol: TransportProtocol
    transfer_latency_ms: float      # time to move data across the link
    data_delivered: bool             # False = packet dropped (UDP only)
    retransmissions: int             # TCP only
    effective_bandwidth_mbps: float  # actual throughput achieved


class TransportLayer:
    """
    Simulates TCP and UDP transport for task payloads.

    Args:
        tcp_retransmit_delay_ms: per-retransmission penalty (ms)
        udp_loss_penalty_ms: latency added when a UDP frame is lost (0 = fail fast)
    """

    def __init__(
        self,
        tcp_retransmit_delay_ms: float = 20.0,
        udp_loss_penalty_ms: float = 0.0,
        rng: Optional[random.Random] = None,
    ):
        self.tcp_retransmit_ms = tcp_retransmit_delay_ms
        self.udp_loss_penalty_ms = udp_loss_penalty_ms
        self.rng = rng or random.Random(42)

    def transmit(
        self,
        protocol: TransportProtocol,
        data_size_mb: float,
        bandwidth_mbps: float,
        packet_loss: float,
        latency_ms: float,
    ) -> TransportResult:
        if protocol == TransportProtocol.TCP:
            return self._tcp_transmit(data_size_mb, bandwidth_mbps, packet_loss, latency_ms)
        else:
            return self._udp_transmit(data_size_mb, bandwidth_mbps, packet_loss, latency_ms)

    # ------------------------------------------------------------------
    # TCP
    # ------------------------------------------------------------------

    def _tcp_transmit(
        self,
        data_size_mb: float,
        bandwidth_mbps: float,
        packet_loss: float,
        latency_ms: float,
    ) -> TransportResult:
        # Effective bandwidth with TCP congestion window reduction
        # AIMD model: Mathis formula — throughput ∝ 1/sqrt(loss)
        if packet_loss > 0:
            loss_factor = min(1.0, 1.0 / math.sqrt(packet_loss + 1e-6) * 0.05)
            effective_bw = bandwidth_mbps * min(1.0, loss_factor)
        else:
            effective_bw = bandwidth_mbps

        effective_bw = max(0.1, effective_bw)

        # Transfer time: data_size in Mb / bandwidth in Mbps
        data_size_mb_bits = data_size_mb * 8.0
        base_transfer_ms = (data_size_mb_bits / effective_bw) * 1000.0

        # Retransmissions
        retransmits = 0
        extra_delay_ms = 0.0
        if packet_loss > 0:
            # Expected number of retransmissions using geometric distribution
            expected_retrans = packet_loss / (1.0 - packet_loss + 1e-6)
            retransmits = int(self.rng.expovariate(1.0 / max(expected_retrans, 1e-3)))
            retransmits = min(retransmits, 10)  # cap at 10
            extra_delay_ms = retransmits * self.tcp_retransmit_ms

        total_ms = base_transfer_ms + extra_delay_ms

        return TransportResult(
            protocol=TransportProtocol.TCP,
            transfer_latency_ms=total_ms,
            data_delivered=True,
            retransmissions=retransmits,
            effective_bandwidth_mbps=effective_bw,
        )

    # ------------------------------------------------------------------
    # UDP
    # ------------------------------------------------------------------

    def _udp_transmit(
        self,
        data_size_mb: float,
        bandwidth_mbps: float,
        packet_loss: float,
        latency_ms: float,
    ) -> TransportResult:
        # Check if the UDP datagram is lost
        # Multi-fragment model: large payloads have higher loss probability
        num_fragments = max(1, int(data_size_mb * 8 / 0.15))  # ~150Kbit fragments
        drop_prob = 1.0 - (1.0 - packet_loss) ** num_fragments
        delivered = self.rng.random() > drop_prob

        effective_bw = bandwidth_mbps  # no congestion control

        if delivered:
            data_size_mb_bits = data_size_mb * 8.0
            transfer_ms = (data_size_mb_bits / effective_bw) * 1000.0
        else:
            # Partial delivery / timeout
            transfer_ms = self.udp_loss_penalty_ms

        return TransportResult(
            protocol=TransportProtocol.UDP,
            transfer_latency_ms=transfer_ms,
            data_delivered=delivered,
            retransmissions=0,
            effective_bandwidth_mbps=effective_bw if delivered else 0.0,
        )
