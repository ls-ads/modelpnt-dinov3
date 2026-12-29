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
        with self.assertRaises(ValueError):
            samples(images, Profile(image_size=1024))
        wide = Profile(batch=4)
        front, back = samples(images, wide)
        self.assertTrue(torch.equal(front[0], images.repeat(2,1,1,1)))
        self.assertTrue(torch.equal(front[0], back[0].flip(0)))
        many = x.repeat(2,1,1)
        self.assertTrue(torch.equal(ordered([many, many.flip(0)], wide)[0], x))
        many[3] *= -1
        with self.assertRaises(ValueError):
            ordered([many, many.flip(0)], wide)
        with self.assertRaises(ValueError):
            samples(images[:1].expand_as(images), pair)
        images[0, 0, 0, 0] = float("nan")
        with self.assertRaises(ValueError):
            samples(images, pair)
