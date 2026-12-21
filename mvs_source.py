"""Hikrobot MVS SDK source via GStreamer appsrc.

MVS SDK has no GStreamer plugin, so a background Python thread opens the
camera through MvCameraControl_class, grabs YUY2 frames and pushes them into
an appsrc. Everything downstream (NV12 convert, MPP H.264, RTSP publish)
stays in GStreamer C threads, identical to the Aravis source.

The MVS Python capture loop itself was verified stable for 300s on this board
(mvs_timed.py). The historical "Python loop + appsrc stops" observation was
specific to Aravis; MVS uses its own SDK/libusb stack.

Pipeline:
    appsrc -> tee -> appsink (snapshots, raw YUY2)
                 \\-> videoconvert(NV12) -> mpph264enc -> h264parse -> rtspclientsink
"""

import ctypes
import os
import sys
import threading
import time
from ctypes import byref, cast, memset, sizeof, POINTER

import gi

gi.require_version("Gst", "1.0")

from gi.repository import Gst  # noqa: E402

from .base import SourceBase, SourceError  # noqa: E402
from .codec import encoder_convert, h264_encoder  # noqa: E402
from .config import Config  # noqa: E402
from .detect import SourceSpec  # noqa: E402
from .log import log  # noqa: E402
from .snapshot import raw_to_jpeg, raw_to_png, snapshot_path  # noqa: E402

MVS_IMPORT = "/opt/MVS/Samples/aarch64/Python/MvImport"


def _load_mvs():
    """Import MvCameraControl_class and set the runtime env it requires."""
    mvimport = os.environ.get("MVS_IMPORT", MVS_IMPORT)
    if not os.path.isdir(mvimport):
        raise SourceError(f"MVS python binding missing: {mvimport}")
    if not os.environ.get("MVCAM_COMMON_RUNENV"):
        os.environ["MVCAM_COMMON_RUNENV"] = "/opt/MVS/lib"
    if mvimport not in sys.path:
        sys.path.insert(0, mvimport)
    import MvCameraControl_class as M  # noqa: WPS433
    return M


class MvsSource(SourceBase):
    kind = "mvs"

    def __init__(self, cfg: Config, spec: SourceSpec):
        super().__init__(cfg, spec)
        self._M = None
        self._camera = None
        self._grabbing = False
        self._opened = False
        self._created = False
        self._appsrc = None
        self._snap_sink = None
        self._snap_format = "YUY2"
        self._capture_thread = None
        self._push_errors = 0
        self._bad_frames = 0
        self._width = 2448
        self._height = 2048

    # -- camera ------------------------------------------------------------
    def _open_camera(self):
        M = _load_mvs()
        self._M = M
        MvCamera = M.MvCamera
        MvCamera.MV_CC_Initialize()
        camera = MvCamera()
        devices = M.MV_CC_DEVICE_INFO_LIST()
        rc = MvCamera.MV_CC_EnumDevices(M.MV_USB_DEVICE, devices)
        if rc != 0 or devices.nDeviceNum == 0:
            raise SourceError(f"MVS enum failed rc=0x{rc:x} count={devices.nDeviceNum}")
        dev = cast(devices.pDeviceInfo[0], POINTER(M.MV_CC_DEVICE_INFO)).contents
        rc = camera.MV_CC_CreateHandle(dev)
        if rc != 0:
            raise SourceError(f"MVS CreateHandle failed 0x{rc:x}")
        self._created = True
        rc = camera.MV_CC_OpenDevice(M.MV_ACCESS_Exclusive, 0)
        if rc != 0:
            raise SourceError(f"MVS OpenDevice failed 0x{rc:x}")
        self._opened = True

        width = int(os.environ.get("MVS_WIDTH", str(self.cfg.aravis_width)))
        height = int(os.environ.get("MVS_HEIGHT", str(self.cfg.aravis_height)))
        fps = float(os.environ.get("MVS_FPS", str(self.cfg.aravis_fps)))
        exp = float(os.environ.get("MVS_EXPOSURE_US", str(self.cfg.aravis_exposure_us)))
        pixel = os.environ.get("MVS_PIXEL_FORMAT", "YUV422_YUYV_Packed")
        self._width, self._height = width, height

        settings = [
            ("TriggerMode", camera.MV_CC_SetEnumValueByString("TriggerMode", "Off")),
            ("PixelFormat", camera.MV_CC_SetEnumValueByString("PixelFormat", pixel)),
            ("Width", camera.MV_CC_SetIntValue("Width", width)),
            ("Height", camera.MV_CC_SetIntValue("Height", height)),
            ("AcquisitionFrameRateEnable",
             camera.MV_CC_SetBoolValue("AcquisitionFrameRateEnable", True)),
            ("AcquisitionFrameRate", camera.MV_CC_SetFloatValue("AcquisitionFrameRate", fps)),
            ("ExposureAuto", camera.MV_CC_SetEnumValueByString("ExposureAuto", "Off")),
            ("ExposureTime", camera.MV_CC_SetFloatValue("ExposureTime", exp)),
        ]
        for name, rc in settings:
            if rc != 0:
                raise SourceError(f"MVS set {name} failed 0x{rc:x}")

        rc = camera.MV_CC_StartGrabbing()
        if rc != 0:
            raise SourceError(f"MVS StartGrabbing failed 0x{rc:x}")
        self._grabbing = True
        self._camera = camera
        log(
            f"mvs: camera opened {width}x{height} {pixel} "
            f"fps={fps:g} exposure_us={exp:g}"
        )
        return fps

    def _stop_capture_thread(self) -> None:
        self._stop.set()
        thread = self._capture_thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=3.0)
            if thread.is_alive():
                log("mvs: capture thread did not stop before SDK handle close")
        self._capture_thread = None

    def _close_camera(self):
        if self._camera is None:
            # Still need to finalize even if open failed midway
            if self._M is not None:
                try:
                    self._M.MvCamera.MV_CC_Finalize()
                except Exception:
                    pass
            return
        if self._grabbing:
            try:
                self._camera.MV_CC_StopGrabbing()
            except Exception:
                pass
            self._grabbing = False
        if self._opened:
            try:
                self._camera.MV_CC_CloseDevice()
            except Exception:
                pass
            self._opened = False
        if self._created:
            try:
                self._camera.MV_CC_DestroyHandle()
            except Exception:
                pass
            self._created = False
        try:
            self._M.MvCamera.MV_CC_Finalize()
        except Exception:
            pass
        self._camera = None

    # -- pipeline ----------------------------------------------------------
    def _build_pipeline(self, fps: float) -> Gst.Pipeline:
        gst_format = "YUY2"
        # MVS_CONVERT=nv12 (default) = the historical safe path.
        # MVS_CONVERT=none = feed native YUY2 straight to mpph264enc; MPP VEPU
        # supports YUY2 natively and GST_MPP_NO_RGA=1 avoids the broken RGA blit.
        convert_mode = os.environ.get("MVS_CONVERT", "nv12").strip().lower()
        if convert_mode in ("none", "direct", "yuy2"):
            convert = ""
            log("mvs: convert=none (native YUY2 -> mpph264enc, no videoconvert)")
        else:
            convert = encoder_convert(self.cfg, gst_format)
        # MVS_SINK=fakesink lets us validate capture+encode without RTSP.
        sink_mode = os.environ.get("MVS_SINK", "rtsp").strip().lower()
        if sink_mode == "fakesink":
            tail_sink = "fakesink sync=false"
        else:
            tail_sink = (
                f"rtspclientsink location={self.cfg.publish_url} "
                "protocols=tcp latency=0"
            )
        desc = (
            "appsrc name=src is-live=true do-timestamp=true "
            "block=false min-latency=0 max-latency=20000000 "
            f"caps=video/x-raw,format={gst_format},width={self._width},"
            f"height={self._height},framerate={fps:g}/1 ! "
            "tee name=snap_t "
            "snap_t. ! queue leaky=downstream max-size-buffers=4 "
            "max-size-time=0 ! appsink name=snap emit-signals=false "
            "sync=false max-buffers=4 drop=true "
            "snap_t. ! queue leaky=downstream max-size-buffers=20 "
            "max-size-time=0 ! "
            f"{convert}"
            f"{h264_encoder(self.cfg)} ! "
            "h264parse name=parse_out config-interval=-1 ! "
            "queue leaky=downstream max-size-buffers=20 max-size-time=0 ! "
            f"{tail_sink}"
        )
        pipeline = Gst.parse_launch(desc)
        self._appsrc = pipeline.get_by_name("src")
        self._snap_sink = pipeline.get_by_name("snap")
        self._snap_format = gst_format
        self._attach_counter(pipeline, "parse_out")
        return pipeline

    # -- capture thread ----------------------------------------------------
    def _capture_loop(self):
        M = self._M
        camera = self._camera
        MV_FRAME_OUT = M.MV_FRAME_OUT
        timeout_ms = int(os.environ.get("MVS_TIMEOUT_MS", "1500"))
        consecutive_bad = 0
        log("mvs: capture thread started")
        while not self._stop.is_set():
            frame = MV_FRAME_OUT()
            memset(byref(frame), 0, sizeof(frame))
            rc = camera.MV_CC_GetImageBuffer(frame, timeout_ms)
            if rc != 0 or not frame.pBufAddr:
                self._bad_frames += 1
                consecutive_bad += 1
                if consecutive_bad == 1 or consecutive_bad % 20 == 0:
                    log(f"mvs: GetImageBuffer no frame rc=0x{rc:x} consecutive={consecutive_bad}")
                continue
            consecutive_bad = 0
            try:
                info = frame.stFrameInfo
                # pBufAddr is a POINTER; string_at reads nFrameLen bytes from it.
                data = ctypes.string_at(frame.pBufAddr, info.nFrameLen)
                gst_buf = Gst.Buffer.new_wrapped(data)
                flow = self._appsrc.emit("push-buffer", gst_buf)
                if int(flow) < 0:
                    self._push_errors += 1
            except Exception as exc:
                self._bad_frames += 1
                log(f"mvs: push buffer failed: {exc}")
            finally:
                camera.MV_CC_FreeImageBuffer(frame)
        log("mvs: capture thread stopped")

    # -- lifecycle ---------------------------------------------------------
    def _start_capture(self):
        self._capture_thread = threading.Thread(
            target=self._capture_loop, name="mvs-capture", daemon=True
        )
        self._capture_thread.start()

    def _playing_with_capture(self, pipeline: Gst.Pipeline) -> None:
        """Like base._playing(), but start the appsrc feeder right after
        requesting PLAYING so the live source can preroll on the first buffer.
        """
        self._pipeline = pipeline
        self._bus = pipeline.get_bus()
        pipeline.set_state(Gst.State.PLAYING)
        self._start_capture()
        deadline = time.monotonic() + 20
        reached = False
        while time.monotonic() < deadline:
            ret, state, _pending = pipeline.get_state(0.2 * Gst.SECOND)
            if state == Gst.State.PLAYING:
                reached = True
                break
            msg = self._bus.timed_pop_filtered(0, Gst.MessageType.ERROR)
            if msg is not None:
                err, debug = msg.parse_error()
                raise SourceError(f"pipeline error: {err.message} ({debug})")
            time.sleep(0.1)
        if not reached:
            raise SourceError("pipeline failed to reach PLAYING")

    def start(self) -> None:
        fps = self._open_camera()
        pipeline = self._build_pipeline(fps)
        self._playing_with_capture(pipeline)
        log(f"mvs: publishing to {self.cfg.publish_url}")

    def _rebuild(self) -> bool:
        """Rebuild SDK camera + pipeline after a stream error."""
        log("mvs: rebuild requested")
        self._stop_capture_thread()
        self._close_camera()
        if self._pipeline is not None:
            self._pipeline.set_state(Gst.State.NULL)
            self._pipeline = None
        self._bus = None
        self._probes.clear()
        time.sleep(2.0)
        try:
            fps = self._open_camera()
            pipeline = self._build_pipeline(fps)
            self._playing_with_capture(pipeline)
        except (SourceError, Exception) as exc:
            log(f"mvs: rebuild failed: {exc}")
            return False
        self._last_frame = time.time()
        log("mvs: pipeline restarted in-process")
        return True

    def run(self) -> int:
        rc = 0
        failures = 0
        try:
            while not self._stop.is_set():
                if not self._check_bus():
                    if self._stop.is_set():
                        rc = 1
                        break
                    self._stop_capture_thread()
                    failures += 1
                    if failures > 3:
                        rc = 1
                        break
                    log(f"mvs: stream died, rebuilding ({failures}/3)")
                    if not self._rebuild():
                        rc = 1
                        break
                    self._stop.clear()
                    continue
                if not self._watchdog():
                    rc = 1
                    break
                if failures and time.time() - self._last_frame < 3:
                    failures = 0
                self._report()
        finally:
            self.stop()
        return rc

    # -- snapshot ----------------------------------------------------------
    def snapshot(self, tag: str = ""):
        with self._snapshot_lock:
            while self._snap_sink.emit("try-pull-sample", 0) is not None:
                pass
            sample = self._snap_sink.emit("try-pull-sample", 3 * Gst.SECOND)
            if sample is None:
                raise SourceError("snapshot timeout: no camera frame in 3s")
            buf = sample.get_buffer()
            success, info = buf.map(Gst.MapFlags.READ)
            if not success:
                raise SourceError("snapshot: cannot map frame")
            data = bytes(info.data)
            buf.unmap(info)
        path = snapshot_path(self.cfg, self.kind, tag, self.cfg.snapshot_format)
        if self.cfg.snapshot_format == "png":
            ok = raw_to_png(path, data, self._snap_format, self._width, self._height)
        else:
            ok = raw_to_jpeg(path, data, self._snap_format, self._width, self._height)
        if not ok:
            raise SourceError("snapshot encode failed")
        self._snapshots += 1
        log(f"snapshot: {path}")
        return path

    def stop(self) -> None:
        self._stop.set()
        if self._pipeline is not None:
            try:
                self._appsrc.emit("end-stream")
            except Exception:
                pass
            self._pipeline.set_state(Gst.State.NULL)
            self._pipeline = None
        self._bus = None
        self._close_camera()
        self._snap_sink = None
        self._appsrc = None
