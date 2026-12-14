"""Camera interface that ingests frames another program drops into a folder.

indi-allsky does not control the camera.  Each "exposure" checks the inbox once
and queues at most one complete frame, so the exposure period is the polling
interval.  Time and exposure come from the FITS header that accompanies each
JPEG (see ``file_inbox_reader.py``).  There is no gain and no temperature
sensor: gain is reported as 0 and the temperature keeps the -273.15 placeholder
that indi-allsky treats as "no sensor".

Settings come from environment variables: in docker/.env when indi-allsky runs
in Docker, or in /etc/indi-allsky/indi-allsky.env (read by indi-allsky.service)
when it does not.

  INDIALLSKY_INBOX_DIR              folder to read (default /inbox)
  INDIALLSKY_INBOX_PATTERN          JPEG names to take, any case (default *.jpg)
  INDIALLSKY_INBOX_SETTLE_SECONDS   files must be unchanged this long (default 5)
  INDIALLSKY_INBOX_WAIT_SECONDS     reject a broken or unpaired frame after this long (default 120)
  INDIALLSKY_INBOX_CAMERA_NAME      camera name shown by indi-allsky (default File Inbox Camera)
  INDIALLSKY_INBOX_WIDTH            image width (default 640)
  INDIALLSKY_INBOX_HEIGHT           image height (default 480)
  INDIALLSKY_INBOX_PIXEL_UM         pixel size in micrometres (default 7.4)
"""

import os
import time
import logging

from .pycurl_camera import IndiClientPycurl
from .file_inbox_reader import FileInboxReader


logger = logging.getLogger('indi_allsky')


class IndiClientFileInbox(IndiClientPycurl):

    def __init__(self, *args, **kwargs):
        super(IndiClientFileInbox, self).__init__(*args, **kwargs)

        env = os.environ

        self.ccd_device_name = env.get('INDIALLSKY_INBOX_CAMERA_NAME', 'File Inbox Camera')
        self.ccd_driver_exec = 'file_inbox'

        width = int(env.get('INDIALLSKY_INBOX_WIDTH', 640))
        height = int(env.get('INDIALLSKY_INBOX_HEIGHT', 480))

        self.camera_info = {
            'width'         : width,
            'height'        : height,
            'pixel'         : float(env.get('INDIALLSKY_INBOX_PIXEL_UM', 7.4)),
            'min_gain'      : 0.0,
            'max_gain'      : 0.0,
            'min_binning'   : 1,
            'max_binning'   : 1,
            'min_exposure'  : 0.001,
            'max_exposure'  : 3600.0,
            'cfa'           : None,  # the JPEGs are already debayered
            'bit_depth'     : 8,
        }

        self.inbox = FileInboxReader(
            env.get('INDIALLSKY_INBOX_DIR', '/inbox'),
            pattern=env.get('INDIALLSKY_INBOX_PATTERN', '*.jpg'),
            width=width,
            height=height,
            settle_seconds=float(env.get('INDIALLSKY_INBOX_SETTLE_SECONDS', 5)),
            wait_seconds=float(env.get('INDIALLSKY_INBOX_WAIT_SECONDS', 120)),
        )

        logger.info('File inbox camera reading %s', self.inbox.inbox_p)


    def setCcdExposure(self, exposure, gain, binning, sync=False, timeout=None, sqm_exposure=False):
        # The requested exposure, gain and binning cannot be applied.  Check the
        # inbox once and queue the oldest complete frame, if there is one.
        self.exposureStartTime = time.time()

        if self.gain != gain:
            self.setCcdGain(gain)

        if self.binning != binning:
            self.setCcdBinning(binning)


        frame = self.inbox.next_frame()
        if not frame:
            return


        self.exposure = frame.exposure
        self._expUtils.EXPOSURE_CURRENT = frame.exposure

        jobdata = {
            'filename'    : str(frame.tmp_p),
            'exposure'    : frame.exposure,
            'gain'        : 0.0,
            'binning'     : 1,
            'sqm_exposure': False,
            'exp_time'    : frame.exp_time,
            'exp_elapsed' : frame.exposure,
            'camera_id'   : self.camera_id,
            'camera_name' : self.ccd_device_name,
            'filename_t'  : self._filename_t,
        }

        self.image_q.put(jobdata)


    def getCcdExposureStatus(self):
        # setCcdExposure never leaves an exposure running
        return True, 'READY'


    def abortCcdExposure(self):
        pass
