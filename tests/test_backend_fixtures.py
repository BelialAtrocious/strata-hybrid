import struct
import unittest
import zlib

from run_backends import color_png


class VisionFixtureTests(unittest.TestCase):
    def test_deterministic_color_images_have_valid_chunks_and_pixels(self):
        for rgb in ((255,0,0),(0,0,255)):
            data=color_png(rgb)
            self.assertEqual(data,color_png(rgb))
            self.assertEqual(data[:8],b'\x89PNG\r\n\x1a\n')
            offset=8;chunks={}
            while offset<len(data):
                size=struct.unpack_from('>I',data,offset)[0]
                kind=data[offset+4:offset+8];payload=data[offset+8:offset+8+size]
                self.assertEqual(struct.unpack_from('>I',data,offset+8+size)[0],zlib.crc32(kind+payload))
                chunks[kind]=payload;offset+=12+size
            self.assertEqual(offset,len(data))
            self.assertEqual(struct.unpack('>IIBBBBB',chunks[b'IHDR']),(224,224,8,2,0,0,0))
            self.assertEqual(zlib.decompress(chunks[b'IDAT']),(b'\0'+bytes(rgb)*224)*224)
            self.assertEqual(chunks[b'IEND'],b'')
