import unittest
import torch

from photo_grid import ordered, samples
from profiles import Profile


class EncoderPhotos(unittest.TestCase):
    def test_identity(self):
        self.assertEqual(Profile().tokens, 1029)
        big = Profile(image_size=1024)
        self.assertEqual(big.tokens, 4101)
        self.assertNotEqual(big.identity({}), Profile().identity({}))
        for n in (1024., 256, 768, -512):
            with self.assertRaises(ValueError):
                Profile(image_size=n)

    def test_attention_identity(self):
        self.assertNotEqual(Profile().identity({}), Profile(attention="fp16").identity({}))
        with self.assertRaises(ValueError):
            Profile(attention="fp16", precision="bf16")
        with self.assertRaises(ValueError):
            Profile(attention="unknown")

    def test_order(self):
        images = torch.zeros(2, 3, 512, 512)
        images[1].fill_(1)
        single = samples(images, Profile())
        pair = Profile(batch=2)
        a, b = samples(images, pair)
        self.assertTrue(torch.equal(a[0], images))
        self.assertTrue(torch.equal(b[0][:1], single[1][0]))
        x = torch.randn(2, 1029, 1024)
        self.assertEqual(ordered([x, x.flip(0)], pair)[1], 0.)
        self.assertGreater(ordered([x, x], pair)[1], .1)
        with self.assertRaises(ValueError):
            ordered([x, x], Profile(batch=2, image_size=1024))
        for p in (Profile(image_size=1024), Profile(batch=4)):
            with self.assertRaises(ValueError):
                samples(images, p)
        with self.assertRaises(ValueError):
            samples(images[:1].expand_as(images), pair)
        images[0, 0, 0, 0] = float("nan")
        with self.assertRaises(ValueError):
            samples(images, pair)
