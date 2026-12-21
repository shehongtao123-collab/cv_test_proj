# RK3588 使用 MVS SDK 从工业相机取图方案

## 1. 方案定位

本方案为主方案，适用于海康机器人（Hikrobot）USB3 Vision 工业相机，例如：

- 相机：`MV-CS050-10UC`
- 接口：USB3 Vision
- 系统架构：RK3588 / ARM64
- SDK：MVS 4.9.0.3

当前系统盘已经包含完整的 MVS 运行环境和 Python 示例：

```text
/opt/MVS/lib/aarch64/                         # ARM64 MVS 动态库
/opt/MVS/Samples/aarch64/Python/MvImport/     # Python SDK 绑定
/opt/MVS/Samples/aarch64/Python/General/GrabImage/
/opt/MVS/Samples/aarch64/OpenCV/Python/GrabImage_Cv/
```

工程中已经封装了 MVS 取图源：

```text
/home/w1/3588gst/app/mvs_source.py
```

它完成以下工作：

1. 初始化 MVS SDK；
2. 枚举 USB3 Vision 相机；
3. 创建句柄并独占打开相机；
4. 设置触发模式、分辨率、像素格式、帧率和曝光；
5. 启动连续取流；
6. 使用 `MV_CC_GetImageBuffer()` 获取图像；
7. 将图像送入 GStreamer；
8. 通过 RK3588 MPP 硬编码为 H.264；
9. 推送到 MediaMTX；
10. 接收截图命令时保存 JPEG/PNG。

## 2. 当前系统中的关键资源

### MVS 动态库

```text
/opt/MVS/lib/aarch64/libMvCameraControl.so.4.9.0.3
/opt/MVS/lib/aarch64/libMvUsb3vTL.so.4.9.0.3
/opt/MVS/lib/aarch64/libFormatConversion.so
/opt/MVS/lib/aarch64/MvProducerU3V.cti
```

### Python 绑定

```text
/opt/MVS/Samples/aarch64/Python/MvImport/MvCameraControl_class.py
```

Python 程序导入时需要：

```python
import sys
import os

os.environ["MVCAM_COMMON_RUNENV"] = "/opt/MVS/lib"
sys.path.insert(0, "/opt/MVS/Samples/aarch64/Python/MvImport")
import MvCameraControl_class as M
```

### 官方示例

```text
/opt/MVS/Samples/aarch64/Python/General/GrabImage/GrabImage.py
/opt/MVS/Samples/aarch64/Python/General/Grab_Callback/Grab_Callback.py
/opt/MVS/Samples/aarch64/Python/General/ImageSave/ImageSave.py
/opt/MVS/Samples/aarch64/OpenCV/Python/GrabImage_Cv/GrabImage_Cv.py
```

推荐先阅读 `GrabImage.py`，它对应最基本的“枚举、打开、开始取流、获取图像、停止取流”流程。

## 3. 启用工程内的 MVS 取图

编辑：

```bash
cd /home/w1/3588gst
vim config.env
```

至少设置：

```ini
CAM_SOURCE=mvs
MVS_WIDTH=2448
MVS_HEIGHT=2048
MVS_FPS=20
MVS_EXPOSURE_US=30000
MVS_PIXEL_FORMAT=YUV422_YUYV_Packed
MVS_CONVERT=none
MVS_SINK=rtsp
```

说明：

- `CAM_SOURCE=mvs`：强制使用 MVS，不再优先选择 USB UVC；
- `MVS_PIXEL_FORMAT=YUV422_YUYV_Packed`：当前工程按 YUY2 接收；
- `MVS_CONVERT=none`：让 RK3588 MPP 直接处理 YUY2，减少 CPU 转换；
- 如果硬编码链路出现兼容性问题，可以改为：

```ini
MVS_CONVERT=nv12
```

然后重启：

```bash
sudo systemctl restart 3588gst-camera
sudo systemctl status 3588gst-camera
journalctl -u 3588gst-camera -f
```

正常日志应包含类似内容：

```text
mvs: camera opened 2448x2048 YUV422_YUYV_Packed fps=20 exposure_us=30000
mvs: capture thread started
mvs: publishing to rtsp://127.0.0.1:8554/cam
```

## 4. 最小化 MVS 取图流程

不经过工程推流时，核心流程如下：

```python
import ctypes
import os
import sys
from ctypes import byref, cast, sizeof, POINTER

os.environ["MVCAM_COMMON_RUNENV"] = "/opt/MVS/lib"
sys.path.insert(0, "/opt/MVS/Samples/aarch64/Python/MvImport")
import MvCameraControl_class as M

M.MvCamera.MV_CC_Initialize()
camera = M.MvCamera()
devices = M.MV_CC_DEVICE_INFO_LIST()

rc = M.MvCamera.MV_CC_EnumDevices(M.MV_USB_DEVICE, devices)
if rc != 0 or devices.nDeviceNum == 0:
    raise RuntimeError("没有找到 MVS USB3 Vision 相机")

device = cast(
    devices.pDeviceInfo[0],
    POINTER(M.MV_CC_DEVICE_INFO),
).contents

camera.MV_CC_CreateHandle(device)
camera.MV_CC_OpenDevice(M.MV_ACCESS_Exclusive, 0)

camera.MV_CC_SetEnumValueByString("TriggerMode", "Off")
camera.MV_CC_SetEnumValueByString(
    "PixelFormat", "YUV422_YUYV_Packed"
)
camera.MV_CC_StartGrabbing()

frame = M.MV_FRAME_OUT()
ctypes.memset(byref(frame), 0, sizeof(frame))
rc = camera.MV_CC_GetImageBuffer(frame, 1500)

if rc == 0 and frame.pBufAddr:
    image_bytes = ctypes.string_at(
        frame.pBufAddr,
        frame.stFrameInfo.nFrameLen,
    )
    width = frame.stFrameInfo.nWidth
    height = frame.stFrameInfo.nHeight
    # image_bytes 是一帧 YUY2 原始图像，可交给 OpenCV/GStreamer 转换
    camera.MV_CC_FreeImageBuffer(frame)

camera.MV_CC_StopGrabbing()
camera.MV_CC_CloseDevice()
camera.MV_CC_DestroyHandle()
M.MvCamera.MV_CC_Finalize()
```

实际项目中优先复用 `app/mvs_source.py`，不要重复实现 SDK 生命周期管理。

## 5. 取单张图片

工程使用 UDP 服务触发截图：

```bash
echo -n "snap mvs_test" | nc -u -w 2 127.0.0.1 8090
ls -lt /home/w1/3588gst/snapshots | head
```

配置中的截图目录为：

```ini
SNAPSHOT_DIR=/home/w1/3588gst/snapshots
SNAPSHOT_FORMAT=png
```

如果希望保存 JPEG：

```ini
SNAPSHOT_FORMAT=jpg
```

截图脚本也可以使用：

```bash
/home/w1/3588gst/tools/snap.sh 127.0.0.1 8090 mvs_test
```

## 6. 验证步骤

### 检查相机是否被 USB 识别

```bash
lsusb
```

### 检查 MVS Python 绑定

```bash
python3 - <<'PY'
import os
import sys
os.environ["MVCAM_COMMON_RUNENV"] = "/opt/MVS/lib"
sys.path.insert(0, "/opt/MVS/Samples/aarch64/Python/MvImport")
import MvCameraControl_class
print("MVS Python binding: OK")
PY
```

### 检查工程日志

```bash
journalctl -u 3588gst-camera -n 100 --no-pager
```

### 检查流

```bash
gst-launch-1.0 rtspsrc \
  location=rtsp://127.0.0.1:8554/cam \
  protocols=tcp latency=100 \
  ! rtph264depay ! h264parse ! avdec_h264 ! fakesink
```

## 7. 常见问题

### `MVS python binding missing`

检查目录：

```bash
ls /opt/MVS/Samples/aarch64/Python/MvImport
```

### `MVS enum failed`

依次检查：

```bash
lsusb
fuser -v /dev/bus/usb/*/*
```

同一台相机不能同时被 MVS、Aravis、MVS 工具或其他服务打开。停止其他相机服务后再试。

### `GetImageBuffer` 一直超时

检查：

1. USB 线是否为 USB3；
2. 是否接在 RK3588 的 USB3 口；
3. 相机是否已经被其他进程占用；
4. `PixelFormat`、宽高是否为相机支持的组合；
5. 相机是否需要外部触发。

当前代码使用：

```text
TriggerMode = Off
```

如果现场相机配置为外部触发，需要改成触发模式并配置触发源，不能继续按自由采集模式取图。

## 8. 结论

MVS 是本系统的首选取图方案。系统盘中已经具备：

- ARM64 MVS 动态库；
- USB3 Vision 驱动/GenTL 文件；
- Python 绑定；
- 官方示例；
- 工程内 MVS 取图封装；
- 截图、MPP 编码和 RTSP 推流链路。

实际部署时将 `CAM_SOURCE=mvs` 固定下来即可。
