"""Forward error correction: the erasure code, the wire format, and FEC over a lossy link."""

from __future__ import annotations

import itertools
import math
import random
import threading
import unittest

import numpy as np

from jmdst.net import GroundServer, LinkConfig, LinkRelay, RemoteDetector
from jmdst.net.fec import MAX_BLOCK, Layout, cauchy, decode_block, encode_block, gf_inv, gf_mul, parity_count, survival_probability
from jmdst.net.protocol import (
    DETECT_REQUEST, DETECT_RESPONSE, FEC_HEADER, FRAGMENT_HEADER, MAGIC, VERSION, Reassembler, fragment,
    parity_datagrams,
)

from test_net_nodes import _FakeYolo, _image


def _body(n: int, seed: int = 0) -> bytes:
    return np.random.default_rng(seed).integers(0, 256, n, dtype=np.uint8).tobytes()


class FieldAndCodeTests(unittest.TestCase):
    def test_field_inverse_and_distributivity(self) -> None:
        for a in range(1, 256):
            self.assertEqual(gf_mul(a, gf_inv(a)), 1)
        rng = random.Random(0)
        for _ in range(500):
            a, b, c = rng.randrange(256), rng.randrange(256), rng.randrange(256)
            self.assertEqual(gf_mul(a, b ^ c), gf_mul(a, b) ^ gf_mul(a, c))
            self.assertEqual(gf_mul(a, b), gf_mul(b, a))

    def test_any_k_of_k_plus_m_rebuild_the_data(self) -> None:
        rng = np.random.default_rng(1)
        for k, m in [(1, 1), (1, 3), (2, 2), (5, 3), (75, 4), (200, 53)]:
            data = rng.integers(0, 256, (k, 37), dtype=np.uint8)
            symbols = dict(enumerate(np.concatenate([data, encode_block(data, m)])))
            subsets = (itertools.combinations(range(k + m), k) if math.comb(k + m, k) <= 60
                       else (random.Random(s).sample(range(k + m), k) for s in range(30)))
            for keep in subsets:
                out, rebuilt = decode_block(k, m, {i: symbols[i] for i in keep})
                self.assertTrue(np.array_equal(out, data), (k, m, keep))
                self.assertEqual(rebuilt, sum(i not in keep for i in range(k)))

    def test_fewer_than_k_symbols_cannot_decode(self) -> None:
        data = np.zeros((4, 8), dtype=np.uint8)
        symbols = dict(enumerate(np.concatenate([data, encode_block(data, 2)])))
        with self.assertRaises(ValueError):
            decode_block(4, 2, {i: symbols[i] for i in (0, 1, 4)})

    def test_cauchy_matrix_is_bounded_by_the_field(self) -> None:
        self.assertEqual(cauchy(3, 5).shape, (3, 5))
        with self.assertRaises(ValueError):
            cauchy(10, 250)

    def test_parity_count_and_survival_theory(self) -> None:
        self.assertEqual([parity_count(75, r) for r in (0, 0.05, 0.1, 1.0)], [0, 4, 8, 75])
        self.assertEqual(parity_count(1, 0.01), 1)  # any FEC protects a one-datagram reply with one copy
        self.assertAlmostEqual(survival_probability(75, 0, 0.005), 0.995**75)
        self.assertGreater(survival_probability(75, 4, 0.02), 0.97)

    def test_layout_spreads_large_messages_over_blocks(self) -> None:
        layout = Layout(k=600, n=660)
        self.assertEqual(layout.blocks, 3)
        positions = {layout.locate(i) for i in range(660)}
        self.assertEqual(len(positions), 660)  # every datagram has its own slot
        for b in range(layout.blocks):
            self.assertLessEqual(layout.block_k(b) + layout.block_m(b), MAX_BLOCK)
            self.assertEqual(layout.block_k(b), 200)
            self.assertEqual(layout.block_m(b), 20)
        # Consecutive datagrams land in different blocks, so a burst is shared out.
        self.assertEqual({layout.locate(i)[0] for i in range(3)}, {0, 1, 2})


class WireFormatTests(unittest.TestCase):
    def test_fec_off_is_the_version_1_wire_format_byte_for_byte(self) -> None:
        body = _body(5000)
        chunk = 1400 - FRAGMENT_HEADER.size
        expected = [FRAGMENT_HEADER.pack(MAGIC, VERSION, DETECT_REQUEST, 7, i, 4) + body[i * chunk:(i + 1) * chunk]
                    for i in range(4)]
        self.assertEqual(fragment(DETECT_REQUEST, 7, body, 1400), expected)
        self.assertEqual(fragment(DETECT_REQUEST, 7, body, 1400, fec=0.0), expected)
        self.assertEqual(parity_datagrams(expected[0]), 0)

    def test_link_log_header_still_parses_with_fec(self) -> None:
        frags = fragment(DETECT_REQUEST, 9, _body(20_000), 1400, fec=0.1)
        k = -(-20_000 // (1400 - FEC_HEADER.size))
        for i, f in enumerate(frags):
            magic, _v, msg_type, msg_id, index, count = FRAGMENT_HEADER.unpack_from(f[:12])
            self.assertEqual((magic, msg_type, msg_id, index, count), (MAGIC, DETECT_REQUEST, 9, i, len(frags)))
            self.assertLessEqual(len(f), 1400)
        self.assertEqual(len(frags), k + math.ceil(0.1 * k))
        self.assertEqual(parity_datagrams(frags[0]), len(frags) - k)

    def test_every_loss_pattern_up_to_m_is_recovered(self) -> None:
        body = _body(30_000, seed=2)
        frags = fragment(DETECT_REQUEST, 3, body, 1400, fec=0.1)
        n = len(frags)
        m = parity_datagrams(frags[0])
        rng = random.Random(3)
        patterns = [range(m), range(n - m, n), range(n // 2, n // 2 + m)]  # head, tail (all parity), burst
        patterns += [rng.sample(range(n), m) for _ in range(20)]
        for lost in patterns:
            r = Reassembler()
            kept = [f for i, f in enumerate(frags) if i not in set(lost)]
            rng.shuffle(kept)
            done = [msg for msg in (r.add(f, 1.0) for f in kept) if msg is not None]
            self.assertEqual(len(done), 1, list(lost))
            msg = done[0]
            self.assertEqual(msg.body, body)
            self.assertEqual((msg.fragments, msg.parity), (n, m))
            self.assertEqual(msg.recovered, sum(i < n - m for i in lost))
            self.assertAlmostEqual(msg.fec_ratio, m / (n - m))

    def test_one_loss_too_many_never_completes_and_expires_with_needed_count(self) -> None:
        frags = fragment(DETECT_REQUEST, 4, _body(10_000), 1400, fec=0.25)
        m = parity_datagrams(frags[0])
        r = Reassembler()
        for f in frags[m + 1:]:
            self.assertIsNone(r.add(f, 1.0))
        gone = r.expire(older_than=2.0)
        self.assertEqual(len(gone), 1)
        self.assertEqual((gone[0].received, gone[0].expected, gone[0].needed), (len(frags) - m - 1, len(frags), len(frags) - m))

    def test_one_datagram_reply_survives_losing_either_copy(self) -> None:
        body = _body(800)
        frags = fragment(DETECT_RESPONSE, 5, body, 1400, fec=0.1)
        self.assertEqual(len(frags), 2)
        for keep in frags:
            self.assertEqual(Reassembler().add(keep, 0.0).body, body)

    def test_unneeded_parity_after_completion_is_ignored_then_forgotten(self) -> None:
        body = _body(6000)
        frags = fragment(DETECT_REQUEST, 6, body, 1400, fec=0.5)
        m = parity_datagrams(frags[0])
        r = Reassembler(done_ttl_s=2.0)
        done = [msg for msg in (r.add(f, 1.0) for f in frags[: len(frags) - m]) if msg is not None]
        self.assertEqual(len(done), 1)  # completes on the data alone, no decoding
        self.assertEqual(done[0].recovered, 0)
        for f in frags[len(frags) - m:]:
            self.assertIsNone(r.add(f, 1.1))
        self.assertEqual(r.stragglers, m)
        self.assertEqual(r.expire(older_than=10.0), [])  # stragglers left nothing behind
        # Much later the same id is a new message (a restarted edge counts from 1 again).
        again = [msg for msg in (r.add(f, 5.0) for f in frags) if msg is not None]
        self.assertEqual(len(again), 1)

    def test_large_message_over_several_blocks_survives_a_burst(self) -> None:
        body = _body(800_000, seed=4)  # ~580 data datagrams -> 3 blocks
        frags = fragment(DETECT_REQUEST, 8, body, 1400, fec=0.05)
        n, m = len(frags), parity_datagrams(frags[0])
        layout = Layout(n - m, n)
        self.assertGreater(layout.blocks, 1)
        burst = 3 * min(layout.block_m(b) for b in range(layout.blocks))  # spread evenly by round-robin
        r = Reassembler()
        done = [msg for msg in (r.add(f, 1.0) for i, f in enumerate(frags) if not 100 <= i < 100 + burst) if msg]
        self.assertEqual(done[0].body, body)

    def test_garbage_fec_header_is_malformed(self) -> None:
        r = Reassembler()
        bad = FEC_HEADER.pack(MAGIC, 2, DETECT_REQUEST, 1, 0, 3, 5, 10)  # k > n
        self.assertIsNone(r.add(bad + b"x", 0.0))
        self.assertIsNone(r.add(bad[:14], 0.0))  # too short for a version-2 header
        self.assertEqual(r.malformed, 2)


class FecOverLinkTests(unittest.TestCase):
    """Real sockets through the link emulator, seeded loss."""

    def _setup(self, e2g: LinkConfig, g2e: LinkConfig):
        fake = _FakeYolo()
        ground = GroundServer(("127.0.0.1", 0), fake)
        relay = LinkRelay(("127.0.0.1", 0), ground.address, e2g, g2e)
        stops = []
        for target in (ground.serve, relay.run):
            stop = threading.Event()
            thread = threading.Thread(target=target, args=(stop,), daemon=True)
            thread.start()
            stops.append((stop, thread))
        self.addCleanup(lambda: ([s.set() for s, _ in stops], [t.join(2) for _, t in stops],
                                 ground.close(), relay.close()))
        return ground, relay

    def _run(self, fec: float, frames: int = 12):
        ground, relay = self._setup(LinkConfig(loss_pct=5.0, seed=11), LinkConfig(loss_pct=5.0, seed=12))
        remote = RemoteDetector(relay.edge_address, conf=0.5, iou=0.2, imgsz=640, codec="raw",
                                deadline_s=0.5, fec=fec)
        self.addCleanup(remote.close)
        results = [remote(_image((160, 90))) for _ in range(frames)]  # 43 KB raw -> 32 data datagrams
        return remote, ground, results

    def test_fec_rescues_frames_that_packet_loss_destroys_without_it(self) -> None:
        plain, _, plain_results = self._run(fec=0.0)
        coded, ground, coded_results = self._run(fec=0.5)
        lost_plain = sum(r is None for r in plain_results)
        lost_coded = sum(r is None for r in coded_results)
        self.assertGreater(lost_plain, 0)  # 0.95**32 = 19% of requests survive the uplink
        self.assertEqual(lost_coded, 0)  # 16 parity per 32: losing 17 of 48 at 5% is vanishingly rare
        self.assertGreater(ground.stats.recovered_frames, 0)
        ex = coded.exchanges[0]
        self.assertEqual(ex.request_parity, 16)
        self.assertEqual(ex.request_packets, 32 + 16)
        self.assertEqual(ex.response_packets, 2)  # the reply is protected too: data + one parity copy
        for r in coded_results:
            self.assertEqual(len(r), 1)  # exact detections came through


if __name__ == "__main__":
    unittest.main()
