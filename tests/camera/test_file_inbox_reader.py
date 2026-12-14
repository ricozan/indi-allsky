"""Tests for the file inbox camera's frame reader.

The module is loaded by path so the test does not import the camera package,
which needs PyIndi.
"""

import io
import os
import time
import tempfile
import importlib.util
from datetime import datetime
from datetime import timezone
from pathlib import Path
import unittest

import numpy
from astropy.io import fits
from PIL import Image


MODULE_P = Path(__file__).resolve().parents[2].joinpath('indi_allsky', 'camera', 'file_inbox_reader.py')
_spec = importlib.util.spec_from_file_location('file_inbox_reader', MODULE_P)
reader_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(reader_mod)


DATE_OBS = '2026-12-13T00:01:25.538'


def make_jpeg(width=640, height=480):
    img = Image.new('RGB', (width, height), (10, 20, 30))
    buf = io.BytesIO()
    img.save(buf, format='JPEG', quality=90)
    return buf.getvalue()


def make_fits(width=640, height=480, date_obs=DATE_OBS, exptime=60.0):
    # like the SBIG AllSky-340 files: 16-bit unsigned via BZERO, DATE-OBS in UTC, EXPTIME in s
    hdu = fits.PrimaryHDU(numpy.zeros((height, width), dtype=numpy.uint16))
    hdu.header['INSTRUME'] = 'SBIG AllSky-340'
    if date_obs is not None:
        hdu.header['DATE-OBS'] = date_obs
    if exptime is not None:
        hdu.header['EXPTIME'] = exptime
    buf = io.BytesIO()
    hdu.writeto(buf)
    return buf.getvalue()


class TestFileInboxReader(unittest.TestCase):

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.inbox_p = Path(self._tmp.name).joinpath('inbox')
        self.inbox_p.mkdir()
        self.work_p = Path(self._tmp.name).joinpath('work')
        self.work_p.mkdir()

    def tearDown(self):
        self._tmp.cleanup()

    def reader(self, **kwargs):
        options = {
            'pattern'        : 'AllSky*.jpg',
            'settle_seconds' : 0,
            'wait_seconds'   : 0,
            'tmp_dir'        : str(self.work_p),
        }
        options.update(kwargs)
        return reader_mod.FileInboxReader(self.inbox_p, **options)

    def put(self, name, data):
        p = self.inbox_p.joinpath(name)
        p.write_bytes(data)
        return p

    def put_frame(self, stem, jpeg=None, fits_data=None, jpeg_suffix='.JPG', fits_suffix='.FIT'):
        jpeg_p = self.put(stem + jpeg_suffix, make_jpeg() if jpeg is None else jpeg)
        fits_p = self.put(stem + fits_suffix, make_fits() if fits_data is None else fits_data)
        return jpeg_p, fits_p

    def rejected(self):
        rejected_p = self.inbox_p.joinpath('rejected')
        if not rejected_p.exists():
            return []
        return sorted(p.name for p in rejected_p.iterdir())


    def test_good_frame(self):
        jpeg = make_jpeg()
        jpeg_p, fits_p = self.put_frame('AllSkyImage001297316', jpeg=jpeg)

        frame = self.reader().next_frame()

        self.assertEqual(frame.name, 'AllSkyImage001297316.JPG')
        self.assertEqual(frame.exposure, 60.0)
        expected = datetime(2026, 12, 13, 0, 1, 25, 538000, tzinfo=timezone.utc).timestamp()
        self.assertAlmostEqual(frame.exp_time, expected, places=3)

        # the worker gets a lower-case .jpg copy with the same bytes
        self.assertEqual(frame.tmp_p.suffix, '.jpg')
        self.assertEqual(frame.tmp_p.read_bytes(), jpeg)

        # removed from the inbox, so ingested once
        self.assertFalse(jpeg_p.exists())
        self.assertFalse(fits_p.exists())


    def test_oldest_first_one_per_call(self):
        self.put_frame('AllSkyImage001297418')
        self.put_frame('AllSkyImage001297417')
        reader = self.reader()

        self.assertEqual(reader.next_frame().name, 'AllSkyImage001297417.JPG')
        self.assertEqual(reader.next_frame().name, 'AllSkyImage001297418.JPG')
        self.assertIsNone(reader.next_frame())


    def test_partial_upload_ignored(self):
        self.put('AllSkyImage001297316.JPG.filepart', make_jpeg()[:1000])
        self.put('AllSkyImage001297316.FIT', make_fits())

        self.assertIsNone(self.reader(wait_seconds=3600).next_frame())
        self.assertEqual(self.rejected(), [])


    def test_not_settled(self):
        jpeg_p, fits_p = self.put_frame('AllSkyImage001297316')

        self.assertIsNone(self.reader(settle_seconds=3600, wait_seconds=7200).next_frame())
        self.assertTrue(jpeg_p.exists())
        self.assertTrue(fits_p.exists())


    def test_missing_fits_waits_then_rejects(self):
        jpeg_p = self.put('AllSkyImage001297316.JPG', make_jpeg())

        self.assertIsNone(self.reader(wait_seconds=3600).next_frame())
        self.assertTrue(jpeg_p.exists())

        self.assertIsNone(self.reader(wait_seconds=0).next_frame())
        self.assertFalse(jpeg_p.exists())
        self.assertEqual(self.rejected(), ['AllSkyImage001297316.JPG'])


    def test_truncated_jpeg_waits_then_rejects(self):
        jpeg = make_jpeg()
        jpeg_p, fits_p = self.put_frame('AllSkyImage001297316', jpeg=jpeg[:len(jpeg) // 2])

        self.assertIsNone(self.reader(wait_seconds=3600).next_frame())
        self.assertTrue(jpeg_p.exists())

        self.assertIsNone(self.reader(wait_seconds=0).next_frame())
        self.assertEqual(self.rejected(), ['AllSkyImage001297316.FIT', 'AllSkyImage001297316.JPG'])


    def test_corrupt_jpeg_with_markers_rejected(self):
        jpeg = make_jpeg()
        # keep the start and end markers, damage the middle
        damaged = jpeg[:600] + b'\x00' * 200 + jpeg[800:1200] + jpeg[-2:]
        self.put_frame('AllSkyImage001297316', jpeg=damaged)

        self.assertIsNone(self.reader().next_frame())
        self.assertIn('AllSkyImage001297316.JPG', self.rejected())


    def test_truncated_fits_rejected(self):
        self.put_frame('AllSkyImage001297316', fits_data=make_fits()[:100000])

        self.assertIsNone(self.reader().next_frame())
        self.assertIn('AllSkyImage001297316.FIT', self.rejected())


    def test_fits_without_date_obs_rejected(self):
        self.put_frame('AllSkyImage001297316', fits_data=make_fits(date_obs=None))

        self.assertIsNone(self.reader().next_frame())
        self.assertIn('AllSkyImage001297316.JPG', self.rejected())


    def test_wrong_size_rejected(self):
        self.put_frame('AllSkyImage001297316', jpeg=make_jpeg(320, 240))

        self.assertIsNone(self.reader().next_frame())
        self.assertIn('AllSkyImage001297316.JPG', self.rejected())


    def test_rejected_frame_does_not_block_next(self):
        self.put_frame('AllSkyImage001297316', jpeg=b'not a jpeg')
        self.put_frame('AllSkyImage001297317')

        self.assertEqual(self.reader().next_frame().name, 'AllSkyImage001297317.JPG')
        self.assertIn('AllSkyImage001297316.JPG', self.rejected())


    def test_incomplete_frame_holds_back_newer(self):
        self.put('AllSkyImage001297316.JPG', make_jpeg())  # FITS not here yet
        self.put_frame('AllSkyImage001297317')

        self.assertIsNone(self.reader(wait_seconds=3600).next_frame())


    def test_reupload_not_ingested_twice(self):
        reader = self.reader()

        self.put_frame('AllSkyImage001297316')
        self.assertIsNotNone(reader.next_frame())

        jpeg_p, fits_p = self.put_frame('AllSkyImage001297316')
        self.assertIsNone(reader.next_frame())
        self.assertFalse(jpeg_p.exists())
        self.assertFalse(fits_p.exists())


    def test_restarted_counter_not_a_duplicate(self):
        reader = self.reader()

        self.put_frame('AllSkyImage000000001')
        self.assertIsNotNone(reader.next_frame())

        # same name, later observation
        self.put_frame('AllSkyImage000000001', fits_data=make_fits(date_obs='2026-12-14T00:00:00.000'))
        self.assertIsNotNone(reader.next_frame())


    def test_orphan_fits_rejected(self):
        fits_p = self.put('AllSkyImage001297316.FIT', make_fits())

        self.assertIsNone(self.reader(orphan_seconds=3600, wait_seconds=0).next_frame())
        self.assertTrue(fits_p.exists())

        self.assertIsNone(self.reader(orphan_seconds=0, wait_seconds=0).next_frame())
        self.assertEqual(self.rejected(), ['AllSkyImage001297316.FIT'])


    def test_other_files_ignored(self):
        self.put('notes.txt', b'hello')
        self.put('Other0001.jpg', make_jpeg())

        self.assertIsNone(self.reader().next_frame())
        self.assertEqual(self.rejected(), [])


    def test_preserved_old_mtime_still_settles(self):
        # WinSCP keeps the original mtime, which can be old after an outage.
        # Settling must use ctime, which changes when the file is written or renamed.
        jpeg_p, fits_p = self.put_frame('AllSkyImage001297316')
        old = time.time() - 30 * 86400
        os.utime(jpeg_p, (old, old))
        os.utime(fits_p, (old, old))

        frame = self.reader(settle_seconds=5, wait_seconds=120).next_frame()
        self.assertIsNone(frame)  # just renamed into place: ctime is new, so it settles first

        frame = self.reader(settle_seconds=0, wait_seconds=0).next_frame()
        self.assertEqual(frame.name, 'AllSkyImage001297316.JPG')
