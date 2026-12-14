"""Find complete frames in an inbox folder that another program fills.

This is the file handling of the ``file_inbox`` camera interface (see
``file_inbox.py``).  It imports nothing from INDI or Flask, so it can be tested
on its own.

A frame is a JPEG plus a FITS file with the same name stem.  The JPEG is the
image.  The FITS header supplies the metadata: ``DATE-OBS`` (UTC) and
``EXPTIME`` (seconds).  The FITS pixels are not used.

Rules:

* Files still being uploaded are never used.  WinSCP uploads to
  ``<name>.filepart`` and renames when complete; those are ignored.  A frame
  must also have been left untouched (``st_ctime``) for ``settle_seconds``.
* A frame is used only if the JPEG decodes completely, has the expected size,
  and the FITS header is readable and the file is long enough for its data.
* A broken or unpaired frame is retried until neither file has changed for
  ``wait_seconds``, then moved to ``<inbox>/rejected/``.  It is never ingested.
* Frames are taken oldest first (natural sort of the name).  A frame that is
  still arriving holds back the newer ones, so they are ingested in order.
* A frame is removed from the inbox when it is handed over, so it is ingested
  once.  A name seen recently is not ingested again if it is re-uploaded.
"""

import io
import re
import fnmatch
import tempfile
import time
import warnings
import logging
from collections import deque
from datetime import datetime
from datetime import timezone
from pathlib import Path

from PIL import Image


logger = logging.getLogger('indi_allsky')


FITS_SUFFIXES = ('.fit', '.fits', '.fts')
PARTIAL_SUFFIX = '.filepart'
REJECTED_FOLDER = 'rejected'


class InboxFrame(object):
    """A frame copied out of the inbox, ready to be queued."""

    def __init__(self, name, tmp_p, exp_time, exposure):
        self.name = name  # file name of the JPEG in the inbox
        self.tmp_p = tmp_p  # copy for the image worker, which deletes it
        self.exp_time = exp_time  # POSIX timestamp of FITS DATE-OBS
        self.exposure = exposure  # seconds, from FITS EXPTIME


class _Wait(Exception):
    """The oldest frame is not complete yet.  Try again on the next poll."""


class _Reject(Exception):
    """The frame can never be used."""


class FileInboxReader(object):

    def __init__(
        self,
        inbox_dir,
        pattern='*.jpg',
        width=640,
        height=480,
        settle_seconds=5.0,
        wait_seconds=120.0,
        orphan_seconds=3600.0,
        tmp_dir=None,
        remember=5000,
    ):
        self.inbox_p = Path(inbox_dir)
        self.rejected_p = self.inbox_p.joinpath(REJECTED_FOLDER)
        self.pattern = pattern.lower()
        self.width = int(width)
        self.height = int(height)
        self.settle_seconds = float(settle_seconds)
        self.wait_seconds = float(wait_seconds)
        self.orphan_seconds = max(float(orphan_seconds), self.wait_seconds)
        self.tmp_dir = tmp_dir

        # names of frames already ingested, to drop re-uploads
        self._done_q = deque(maxlen=int(remember))
        self._done_set = set()


    def next_frame(self):
        """Return the oldest complete frame as an InboxFrame, or None."""
        try:
            jpeg_list, fits_dict = self._scan()
        except OSError as e:
            logger.error('Inbox: cannot read %s: %s', self.inbox_p, str(e))
            return None


        frame = None
        for jpeg_p in jpeg_list:
            fits_p = fits_dict.get(jpeg_p.stem.lower())

            try:
                frame = self._take(jpeg_p, fits_p)
            except _Wait:
                # keep the order: do not skip past a frame that is still arriving
                break
            except _Reject as e:
                self._reject(str(e), jpeg_p, fits_p)
                continue
            except FileNotFoundError:
                # removed by someone else in the meantime
                continue
            except OSError as e:
                logger.error('Inbox: cannot process %s: %s', jpeg_p.name, str(e))
                break

            if frame:
                break


        jpeg_stems = set(p.stem.lower() for p in jpeg_list)
        for stem, fits_p in fits_dict.items():
            if stem in jpeg_stems:
                continue

            try:
                quiet = time.time() - fits_p.stat().st_ctime
            except FileNotFoundError:
                continue

            if quiet >= self.orphan_seconds:
                self._reject('no JPEG with the same name arrived', fits_p)


        return frame


    def _scan(self):
        jpeg_list = list()
        fits_dict = dict()

        for p in self.inbox_p.iterdir():
            name_l = p.name.lower()

            if name_l.endswith(PARTIAL_SUFFIX):
                continue

            if not p.is_file() or p.is_symlink():
                continue

            if p.suffix.lower() in FITS_SUFFIXES:
                fits_dict[p.stem.lower()] = p
            elif fnmatch.fnmatchcase(name_l, self.pattern):
                jpeg_list.append(p)

        jpeg_list.sort(key=lambda p: self._natural_key(p.name))

        return jpeg_list, fits_dict


    def _take(self, jpeg_p, fits_p):
        now = time.time()

        jpeg_ctime = jpeg_p.stat().st_ctime

        if not fits_p:
            if now - jpeg_ctime < self.wait_seconds:
                raise _Wait()

            raise _Reject('no FITS file with the same name arrived within {0:0.0f}s'.format(self.wait_seconds))


        # time since either file last changed
        quiet = now - max(jpeg_ctime, fits_p.stat().st_ctime)
        if quiet < self.settle_seconds:
            raise _Wait()


        with io.open(str(jpeg_p), 'rb') as f_jpeg:
            jpeg_data = f_jpeg.read()

        try:
            self._check_jpeg(jpeg_data)
            exp_time, exposure, fits_size = self._read_fits(fits_p)

            if fits_size != (self.width, self.height):
                raise _Reject('FITS is {0:d}x{1:d}, expected {2:d}x{3:d}'.format(fits_size[0], fits_size[1], self.width, self.height))
        except _Reject:
            if quiet < self.wait_seconds:
                # may still be changing if the upload did not use a temporary name
                raise _Wait()

            raise


        # name and time together, so a restarted file counter is not mistaken for a re-upload
        done_key = (jpeg_p.name.lower(), exp_time)
        if done_key in self._done_set:
            logger.warning('Inbox: %s was already ingested, removing the new copy', jpeg_p.name)
            self._remove(jpeg_p, fits_p)
            return None


        with tempfile.NamedTemporaryFile(mode='wb', suffix='.jpg', dir=self.tmp_dir, delete=False) as f_tmp:
            f_tmp.write(jpeg_data)  # the same bytes that were checked
            tmp_p = Path(f_tmp.name)


        try:
            self._remove(jpeg_p, fits_p)
        except OSError:
            # leave the frame in the inbox rather than risk ingesting it twice
            tmp_p.unlink()
            raise


        self._remember(done_key)

        logger.info(
            'Inbox: %s, %s UTC, %0.3fs exposure',
            jpeg_p.name,
            datetime.fromtimestamp(exp_time, tz=timezone.utc).strftime('%Y-%m-%d %H:%M:%S'),
            exposure,
        )

        return InboxFrame(jpeg_p.name, tmp_p, exp_time, exposure)


    def _check_jpeg(self, data):
        if data[:2] != b'\xff\xd8':
            raise _Reject('JPEG start marker missing')

        if data.rstrip(b'\x00')[-2:] != b'\xff\xd9':
            raise _Reject('JPEG end marker missing (incomplete file?)')

        try:
            with Image.open(io.BytesIO(data)) as img:
                img.load()  # raises on truncated or corrupt data
                size = img.size
        except Exception as e:  # Pillow raises several exception types for bad data
            raise _Reject('JPEG does not decode: {0:s}'.format(str(e))) from e

        if size != (self.width, self.height):
            raise _Reject('JPEG is {0:d}x{1:d}, expected {2:d}x{3:d}'.format(size[0], size[1], self.width, self.height))


    def _read_fits(self, fits_p):
        """Return (exp_time, exposure, (naxis1, naxis2)) from the FITS header."""
        from astropy.io import fits

        try:
            with warnings.catch_warnings():
                # astropy warns about short files; the size check below reports them
                warnings.simplefilter('ignore')

                with fits.open(fits_p, memmap=False, lazy_load_hdus=True) as hdulist:
                    header = hdulist[0].header
                    data_start = hdulist.fileinfo(0)['datLoc']

            naxis = int(header['NAXIS'])
            if naxis != 2:
                raise _Reject('FITS has NAXIS={0:d}, expected 2'.format(naxis))

            naxis1 = int(header['NAXIS1'])
            naxis2 = int(header['NAXIS2'])
            data_size = naxis1 * naxis2 * abs(int(header['BITPIX'])) // 8

            date_obs = datetime.fromisoformat(str(header['DATE-OBS']).strip())
            exposure = float(header['EXPTIME'])
        except _Reject:
            raise
        except KeyError as e:
            raise _Reject('FITS header has no {0:s}'.format(str(e))) from e
        except (OSError, ValueError, TypeError, IndexError) as e:
            raise _Reject('FITS header unreadable: {0:s}'.format(str(e))) from e


        if fits_p.stat().st_size < data_start + data_size:
            raise _Reject('FITS is {0:d} bytes, data needs {1:d} (incomplete file?)'.format(fits_p.stat().st_size, data_start + data_size))

        if exposure < 0:
            raise _Reject('FITS EXPTIME is negative: {0:f}'.format(exposure))


        if not date_obs.tzinfo:
            date_obs = date_obs.replace(tzinfo=timezone.utc)  # FITS DATE-OBS is UTC


        return date_obs.timestamp(), exposure, (naxis1, naxis2)


    def _remove(self, *path_list):
        for p in path_list:
            if not p:
                continue

            try:
                p.unlink()
            except FileNotFoundError:
                pass


    def _reject(self, reason, *path_list):
        for p in path_list:
            if not p:
                continue

            dest_p = self.rejected_p.joinpath(p.name)

            try:
                self.rejected_p.mkdir(exist_ok=True)

                if dest_p.exists():
                    dest_p = self.rejected_p.joinpath('{0:s}.{1:d}'.format(p.name, int(time.time())))

                p.replace(dest_p)
            except FileNotFoundError:
                continue
            except OSError as e:
                logger.error('Inbox: rejected %s (%s) but cannot move it to %s: %s', p.name, reason, self.rejected_p, str(e))
                continue

            logger.error('Inbox: rejected %s: %s', p.name, reason)


    def _remember(self, done_key):
        if len(self._done_q) == self._done_q.maxlen:
            self._done_set.discard(self._done_q[0])

        self._done_q.append(done_key)
        self._done_set.add(done_key)


    @staticmethod
    def _natural_key(name):
        return [int(t) if t.isdigit() else t for t in re.split(r'(\d+)', name.lower())]
