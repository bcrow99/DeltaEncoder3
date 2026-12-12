"""
java_io.py -- java.io.DataOutputStream / DataInputStream equivalents:
big-endian ints and shorts, Java's signed/unsigned byte reads, booleans and
writeUTF / readUTF strings (Java's modified UTF-8).
"""

import struct


class DataOutput:
    """Collects bytes like a DataOutputStream over a ByteArrayOutputStream."""

    def __init__(self):
        self.buf = bytearray()

    def write_byte(self, v):
        self.buf.append(int(v) & 0xFF)

    def write_short(self, v):
        self.buf += struct.pack(">H", int(v) & 0xFFFF)

    def write_int(self, v):
        self.buf += struct.pack(">I", int(v) & 0xFFFFFFFF)

    def write(self, data):
        self.buf += bytes(data)

    def write_boolean(self, v):
        self.buf.append(1 if v else 0)

    def write_utf(self, s):
        """As DataOutputStream.writeUTF: an unsigned short length, then the
        string in Java's modified UTF-8 (each UTF-16 unit on its own, the
        character 0 as two bytes)."""
        out = bytearray()
        units = s.encode("utf-16-be")
        for k in range(0, len(units), 2):
            c = units[k] << 8 | units[k + 1]
            if 0x0001 <= c <= 0x007F:
                out.append(c)
            elif c <= 0x07FF:
                out += bytes((0xC0 | c >> 6, 0x80 | c & 0x3F))
            else:
                out += bytes((0xE0 | c >> 12, 0x80 | c >> 6 & 0x3F, 0x80 | c & 0x3F))
        if len(out) > 65535:
            raise ValueError("a string too long for write_utf: %d bytes" % len(out))
        self.write_short(len(out))
        self.buf += out

    def size(self):
        return len(self.buf)

    def to_bytes(self):
        return bytes(self.buf)


class DataInput:
    """Reads a bytes object (or a file) like a DataInputStream."""

    def __init__(self, source):
        if isinstance(source, (bytes, bytearray, memoryview)):
            import io
            source = io.BytesIO(bytes(source))
        self.f = source

    def read_fully(self, n):
        data = self.f.read(n)
        if len(data) != n:
            raise EOFError("end of file: wanted %d bytes, got %d" % (n, len(data)))
        return data

    def read_byte(self):
        return struct.unpack(">b", self.read_fully(1))[0]

    def read_unsigned_byte(self):
        return self.read_fully(1)[0]

    def read_short(self):
        return struct.unpack(">h", self.read_fully(2))[0]

    def read_unsigned_short(self):
        return struct.unpack(">H", self.read_fully(2))[0]

    def read_int(self):
        return struct.unpack(">i", self.read_fully(4))[0]

    def read_boolean(self):
        return self.read_fully(1)[0] != 0

    def read_utf(self):
        """As DataInputStream.readUTF: write_utf's strings."""
        data = self.read_fully(self.read_unsigned_short())
        units = []
        k = 0
        while k < len(data):
            c = data[k]
            if c < 0x80:
                units.append(c)
                k += 1
            elif c >> 5 == 0x06 and k + 1 < len(data):
                units.append((c & 0x1F) << 6 | data[k + 1] & 0x3F)
                k += 2
            elif c >> 4 == 0x0E and k + 2 < len(data):
                units.append((c & 0x0F) << 12 | (data[k + 1] & 0x3F) << 6 | data[k + 2] & 0x3F)
                k += 3
            else:
                raise IOError("a malformed string (modified UTF-8)")
        return b"".join(struct.pack(">H", u) for u in units).decode("utf-16-be", "surrogatepass")
