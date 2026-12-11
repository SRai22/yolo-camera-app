"""Lists V4L2 capture devices (skips metadata nodes such as the BRIO's video1/video3)."""
import fcntl, os, re, struct

_VIDIOC_QUERYCAP = 0x80685600
_CAP_VIDEO_CAPTURE, _CAP_VIDEO_CAPTURE_MPLANE, _CAP_META_CAPTURE = 0x1, 0x1000, 0x00800000


def can_capture(index):
    """True if /dev/video<index> can deliver video frames (VIDIOC_QUERYCAP device_caps)."""
    try:
        fd = os.open(f"/dev/video{index}", os.O_RDONLY | os.O_NONBLOCK)
    except OSError:
        return False
    try:
        buf = bytearray(104)
        fcntl.ioctl(fd, _VIDIOC_QUERYCAP, buf)
        device_caps = struct.unpack_from("I", buf, 88)[0]
        return bool(device_caps & (_CAP_VIDEO_CAPTURE | _CAP_VIDEO_CAPTURE_MPLANE)) and not device_caps & _CAP_META_CAPTURE
    except OSError:
        return False
    finally:
        os.close(fd)


def list_cameras(sysfs="/sys/class/video4linux", can_capture=can_capture):
    out = []
    try:
        entries = os.listdir(sysfs)
    except OSError:
        return out
    nodes = sorted((int(m.group(1)) for e in entries if (m := re.fullmatch(r"video(\d+)", e))))
    for n in nodes:
        try:
            name = open(os.path.join(sysfs, f"video{n}", "name")).read().strip()
        except OSError:
            continue
        if can_capture(n):
            out.append({"index": n, "name": f"{name} (video{n})"})
    return out
