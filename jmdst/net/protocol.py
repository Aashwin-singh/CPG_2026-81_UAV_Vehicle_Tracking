"""Wire format between the edge and ground nodes.

Messages are split into datagrams of at most ``mtu`` bytes, each carrying a
12-byte header. There is **no retransmission**: like a real-time video link
over RTP/UDP, a message with any fragment missing is lost. That is what
makes per-packet loss compound over a large frame -- at 1% packet loss a
75-packet JPEG frame arrives intact only 0.99**75 = 47% of the time -- and it
is the behaviour the evaluation needs to see, not something to hide.

Message types
-------------
* ``DETECT_REQUEST`` (edge -> ground): one detection frame, plus the
  post-processing the edge wants (conf, NMS IoU, imgsz). The edge is the only
  place those are configured, so the two nodes cannot disagree about them.
* ``DETECT_RESPONSE`` (ground -> edge): the boxes as float64 (bit-exact with
  the single-process pipeline), plus the ground's timestamps, so the edge
  alone holds a complete, single-clock record of every exchange.
* ``PING`` / ``PONG``: start-up handshake, so an edge never starts while the
  ground is down and silently runs a whole sequence on the tracking branch.

Forward error correction (optional)
-----------------------------------
``fragment(..., fec=ratio)`` appends ``ceil(ratio * k)`` Reed-Solomon parity
datagrams to a message's ``k`` data datagrams (``fec.py``); the receiver
rebuilds the message from any ``k`` of them. FEC datagrams use header
version 2, which extends version 1's 12 bytes with the data-datagram count
and the body length, so the first 12 bytes (all the link log records) parse
the same either way. With ``fec=0`` -- the default -- the datagrams are
byte-for-byte the version-1 ones.
"""

from __future__ import annotations

import io
import json
import struct
from collections import OrderedDict
from dataclasses import dataclass, field

import numpy as np
from PIL import Image

from .fec import Layout, decode_block, encode_block, parity_count

MAGIC = b"JM"
VERSION = 1
VERSION_FEC = 2
DETECT_REQUEST, DETECT_RESPONSE, PING, PONG = 1, 2, 3, 4

FRAGMENT_HEADER = struct.Struct("<2sBBIHH")  # magic, version, type, msg_id, index, count
# Version 2 (FEC): count is data + parity; then data datagrams k and the body length.
FEC_HEADER = struct.Struct("<2sBBIHHHI")
MAX_FEC_RATIO = 4.0
REQUEST_META = struct.Struct("<IdddHB")  # frame_id, send_s, conf, iou, imgsz, codec
RESPONSE_META = struct.Struct("<IddddI")  # frame_id, req_send_s, req_arrival_s, compute_ms, resp_send_s, n
DEFAULT_MTU = 1400  # datagram payload bytes incl. our header; safely under 1472

CODECS = {"raw": 0, "png": 1, "jpeg": 2}
_CODEC_NAMES = {v: k for k, v in CODECS.items()}
_RAW_SIZE = struct.Struct("<HH")


# -- fragmentation ------------------------------------------------------------

def fragment(msg_type: int, msg_id: int, body: bytes, mtu: int = DEFAULT_MTU, fec: float = 0.0) -> list[bytes]:
    """Split ``body`` into datagrams of at most ``mtu`` bytes.

    ``fec`` > 0 adds ``ceil(fec * k)`` parity datagrams (version-2 headers);
    ``fec`` = 0 produces exactly the version-1 datagrams.
    """

    if fec > 0:
        return _fragment_fec(msg_type, msg_id, body, mtu, fec)
    chunk = mtu - FRAGMENT_HEADER.size
    if chunk <= 0:
        raise ValueError(f"mtu {mtu} leaves no room for payload")
    count = max(1, -(-len(body) // chunk))
    if count > 0xFFFF:
        raise ValueError(f"message of {len(body)} bytes needs {count} fragments (max 65535)")
    return [
        FRAGMENT_HEADER.pack(MAGIC, VERSION, msg_type, msg_id, i, count) + body[i * chunk:(i + 1) * chunk]
        for i in range(count)
    ]


def _fragment_fec(msg_type: int, msg_id: int, body: bytes, mtu: int, ratio: float) -> list[bytes]:
    if ratio > MAX_FEC_RATIO:
        raise ValueError(f"FEC ratio {ratio} above the supported {MAX_FEC_RATIO}")
    chunk = mtu - FEC_HEADER.size
    if chunk <= 0:
        raise ValueError(f"mtu {mtu} leaves no room for payload")
    k = max(1, -(-len(body) // chunk))
    m = parity_count(k, ratio)
    n = k + m
    if n > 0xFFFF:
        raise ValueError(f"message of {len(body)} bytes needs {n} fragments with FEC (max 65535)")
    # Every data symbol but the last is exactly `chunk` long; parity symbols are
    # one symbol long, so a one-datagram message gets a parity datagram its size.
    length = chunk if k > 1 else len(body)
    symbols = np.zeros((k, length), dtype=np.uint8)
    flat = np.frombuffer(body, dtype=np.uint8)
    symbols.reshape(-1)[: len(flat)] = flat
    layout = Layout(k, n)
    parity = np.zeros((m, length), dtype=np.uint8)
    for b in range(layout.blocks):
        parity[b::layout.blocks] = encode_block(symbols[b::layout.blocks], layout.block_m(b))

    def head(index: int) -> bytes:
        return FEC_HEADER.pack(MAGIC, VERSION_FEC, msg_type, msg_id, index, n, k, len(body))

    return ([head(i) + body[i * chunk:(i + 1) * chunk] for i in range(k)]
            + [head(k + j) + parity[j].tobytes() for j in range(m)])


def parity_datagrams(datagram: bytes) -> int:
    """Parity datagrams in the message this datagram belongs to (0 without FEC)."""

    if len(datagram) >= FEC_HEADER.size and datagram[2] == VERSION_FEC:
        _magic, _version, _type, _id, _index, n, k, _len = FEC_HEADER.unpack_from(datagram)
        return n - k
    return 0


@dataclass
class Message:
    msg_type: int
    msg_id: int
    body: bytes
    first_arrival: float
    complete: float
    fragments: int  # datagrams the sender sent (data + parity)
    wire_bytes: int  # datagram bytes received, headers included
    parity: int = 0  # parity datagrams among `fragments` (0 = no FEC)
    received: int | None = None  # datagrams received by the time the message completed
    recovered: int = 0  # data datagrams rebuilt from parity

    @property
    def fec_ratio(self) -> float:
        return self.parity / (self.fragments - self.parity) if self.parity else 0.0


@dataclass
class _Partial:
    count: int
    first_arrival: float
    parts: dict[int, bytes] = field(default_factory=dict)
    wire_bytes: int = 0


@dataclass
class _FecPartial:
    layout: Layout
    body_len: int
    first_arrival: float
    have: list[int]  # datagrams received per block
    short: int  # blocks still below their data count
    parts: dict[int, bytes] = field(default_factory=dict)
    wire_bytes: int = 0

    @property
    def count(self) -> int:
        return self.layout.n


@dataclass
class Incomplete:
    msg_type: int
    msg_id: int
    received: int
    expected: int  # datagrams sent
    first_arrival: float
    needed: int | None = None  # datagrams that would have sufficed (< expected with FEC)


class Reassembler:
    """Collect fragments into messages; expire messages that never complete.

    ``done_ttl_s``: with FEC a message completes before all its datagrams are
    in, so the stragglers (unneeded parity) are ignored for this long after
    completion instead of opening a new partial message that would later be
    reported as incomplete.
    """

    def __init__(self, done_ttl_s: float = 2.0) -> None:
        self._partial: dict[tuple[int, int], _Partial | _FecPartial] = {}
        self._done: OrderedDict[tuple[int, int], float] = OrderedDict()
        self.done_ttl_s = done_ttl_s
        self.malformed = 0
        self.stragglers = 0

    def add(self, datagram: bytes, now: float) -> Message | None:
        if len(datagram) < FRAGMENT_HEADER.size:
            self.malformed += 1
            return None
        magic, version, msg_type, msg_id, index, count = FRAGMENT_HEADER.unpack_from(datagram)
        if magic == MAGIC and version == VERSION_FEC:
            return self._add_fec(datagram, now)
        if magic != MAGIC or version != VERSION or index >= count:
            self.malformed += 1
            return None
        key = (msg_type, msg_id)
        partial = self._partial.get(key)
        if partial is None:
            partial = self._partial[key] = _Partial(count, now)
        if index in partial.parts:
            return None  # duplicate
        partial.parts[index] = datagram[FRAGMENT_HEADER.size:]
        partial.wire_bytes += len(datagram)
        if len(partial.parts) < partial.count:
            return None
        del self._partial[key]
        body = b"".join(partial.parts[i] for i in range(partial.count))
        return Message(msg_type, msg_id, body, partial.first_arrival, now, partial.count, partial.wire_bytes,
                       received=partial.count)

    def _add_fec(self, datagram: bytes, now: float) -> Message | None:
        if len(datagram) < FEC_HEADER.size:
            self.malformed += 1
            return None
        _magic, _version, msg_type, msg_id, index, n, k, body_len = FEC_HEADER.unpack_from(datagram)
        if not 1 <= k <= n or index >= n:
            self.malformed += 1
            return None
        key = (msg_type, msg_id)
        while self._done and next(iter(self._done.values())) < now - self.done_ttl_s:
            self._done.popitem(last=False)
        if key in self._done:
            self.stragglers += 1
            return None
        partial = self._partial.get(key)
        if partial is None:
            layout = Layout(k, n)
            partial = self._partial[key] = _FecPartial(layout, body_len, now, [0] * layout.blocks, layout.blocks)
        if index in partial.parts:
            return None  # duplicate
        partial.parts[index] = datagram[FEC_HEADER.size:]
        partial.wire_bytes += len(datagram)
        block, _ = partial.layout.locate(index)
        partial.have[block] += 1
        if partial.have[block] == partial.layout.block_k(block):
            partial.short -= 1
        if partial.short > 0:
            return None
        del self._partial[key]
        self._done[key] = now
        body, recovered = _decode_fec(partial)
        return Message(msg_type, msg_id, body, partial.first_arrival, now, n, partial.wire_bytes,
                       parity=n - k, received=len(partial.parts), recovered=recovered)

    def expire(self, older_than: float) -> list[Incomplete]:
        """Drop partial messages whose first fragment arrived before ``older_than``."""

        stale = [k for k, p in self._partial.items() if p.first_arrival < older_than]
        out = []
        for key in stale:
            p = self._partial.pop(key)
            needed = p.layout.k if isinstance(p, _FecPartial) else p.count
            out.append(Incomplete(key[0], key[1], len(p.parts), p.count, p.first_arrival, needed))
        return out


def _decode_fec(partial: _FecPartial) -> tuple[bytes, int]:
    layout = partial.layout
    if all(i in partial.parts for i in range(layout.k)):
        return b"".join(partial.parts[i] for i in range(layout.k))[: partial.body_len], 0
    length = max(len(p) for p in partial.parts.values())  # a parity datagram is one full symbol
    per_block: list[dict[int, np.ndarray]] = [{} for _ in range(layout.blocks)]
    for index, payload in partial.parts.items():
        symbol = np.zeros(length, dtype=np.uint8)
        symbol[: len(payload)] = np.frombuffer(payload, dtype=np.uint8)
        block, position = layout.locate(index)
        per_block[block][position] = symbol
    data = np.zeros((layout.k, length), dtype=np.uint8)
    recovered = 0
    for b in range(layout.blocks):
        block_data, rebuilt = decode_block(layout.block_k(b), layout.block_m(b), per_block[b])
        data[b::layout.blocks] = block_data
        recovered += rebuilt
    return data.tobytes()[: partial.body_len], recovered


# -- payloads -----------------------------------------------------------------

def encode_image(image: Image.Image, codec: str, jpeg_quality: int = 90) -> bytes:
    """Codec byte + image. ``raw`` and ``png`` are lossless; ``jpeg`` is not."""

    image = image if image.mode == "RGB" else image.convert("RGB")
    if codec == "raw":
        return _RAW_SIZE.pack(*image.size) + image.tobytes()
    buf = io.BytesIO()
    if codec == "png":
        image.save(buf, format="PNG", compress_level=1)
    elif codec == "jpeg":
        image.save(buf, format="JPEG", quality=jpeg_quality)
    else:
        raise ValueError(f"unknown codec {codec!r}; choose from {sorted(CODECS)}")
    return buf.getvalue()


def decode_image(codec_id: int, data: bytes) -> Image.Image:
    if _CODEC_NAMES.get(codec_id) == "raw":
        width, height = _RAW_SIZE.unpack_from(data)
        return Image.frombytes("RGB", (width, height), data[_RAW_SIZE.size:])
    if codec_id not in _CODEC_NAMES:
        raise ValueError(f"unknown codec id {codec_id}")
    return Image.open(io.BytesIO(data)).convert("RGB")


@dataclass(frozen=True)
class DetectRequest:
    frame_id: int
    send_s: float
    conf: float
    iou: float
    imgsz: int
    codec: int
    image_data: bytes


def pack_request(req: DetectRequest) -> bytes:
    return REQUEST_META.pack(req.frame_id, req.send_s, req.conf, req.iou, req.imgsz, req.codec) + req.image_data


def unpack_request(body: bytes) -> DetectRequest:
    frame_id, send_s, conf, iou, imgsz, codec = REQUEST_META.unpack_from(body)
    return DetectRequest(frame_id, send_s, conf, iou, imgsz, codec, body[REQUEST_META.size:])


@dataclass(frozen=True)
class DetectResponse:
    frame_id: int
    request_send_s: float
    request_arrival_s: float  # ground clock == edge clock (one host)
    compute_ms: float  # ground: decode + detect
    response_send_s: float
    detections: list[tuple[np.ndarray, float]]


def pack_response(resp: DetectResponse) -> bytes:
    rows = np.array([[*box, conf] for box, conf in resp.detections], dtype="<f8").reshape(-1, 5)
    meta = RESPONSE_META.pack(
        resp.frame_id, resp.request_send_s, resp.request_arrival_s, resp.compute_ms,
        resp.response_send_s, len(resp.detections),
    )
    return meta + rows.tobytes()


def unpack_response(body: bytes) -> DetectResponse:
    frame_id, req_send, req_arrival, compute_ms, resp_send, n = RESPONSE_META.unpack_from(body)
    rows = np.frombuffer(body, dtype="<f8", count=n * 5, offset=RESPONSE_META.size).reshape(n, 5)
    detections = [(rows[i, :4].astype(np.float64), float(rows[i, 4])) for i in range(n)]
    return DetectResponse(frame_id, req_send, req_arrival, compute_ms, resp_send, detections)


def pack_info(info: dict) -> bytes:
    return json.dumps(info).encode("utf-8")


def unpack_info(body: bytes) -> dict:
    return json.loads(body.decode("utf-8")) if body else {}
