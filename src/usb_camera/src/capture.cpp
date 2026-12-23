#include "usb_camera/capture.hpp"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <linux/videodev2.h>
#include <poll.h>
#include <stdexcept>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

namespace usb_camera
{
namespace fs = std::filesystem;
namespace
{
int xioctl(int fd, unsigned long request, void * arg)
{
  int r = 0;
  do {
    r = ::ioctl(fd, request, arg);
  } while (r == -1 && errno == EINTR);
  return r;
}

std::string read_uvc_serial(const std::string & dev_name)
{
  std::error_code ec;
  fs::path cur = fs::canonical(fs::path("/sys/class/video4linux") / dev_name / "device", ec);
  for (; cur.has_relative_path(); cur = cur.parent_path()) {
    const fs::path serial_file = cur / "serial";
    std::error_code file_ec;
    if (fs::is_regular_file(serial_file, file_ec)) {
      std::ifstream in(serial_file);
      std::string val;
      std::getline(in, val);
      while (!val.empty() && std::isspace(static_cast<unsigned char>(val.back()))) {
        val.pop_back();
      }
      if (!val.empty()) {
        return val;
      }
    }
  }
  return "";
}

uint32_t fourcc(std::string name)
{
  if (name.empty()) return 0;
  for (char & ch : name) ch = static_cast<char>(std::toupper(static_cast<unsigned char>(ch)));
  if (name == "MJPEG") return V4L2_PIX_FMT_MJPEG;
  if (name == "YUYV422") return V4L2_PIX_FMT_YUYV;
  if (name.size() != 4) throw std::invalid_argument("invalid V4L2 input_format: " + name);
  return v4l2_fourcc(name[0], name[1], name[2], name[3]);
}

cv::Mat convert_bgr(uint32_t format, int w, int h, size_t stride, uint8_t * data, size_t size)
{
  int type = CV_8UC2;
  int rows = h;
  int conversion = -1;
  switch (format) {
    case V4L2_PIX_FMT_YUYV: conversion = cv::COLOR_YUV2BGR_YUY2; break;
    case V4L2_PIX_FMT_UYVY: conversion = cv::COLOR_YUV2BGR_UYVY; break;
    case V4L2_PIX_FMT_YVYU: conversion = cv::COLOR_YUV2BGR_YVYU; break;
    case V4L2_PIX_FMT_BGR24: type = CV_8UC3; break;
    case V4L2_PIX_FMT_RGB24: type = CV_8UC3; conversion = cv::COLOR_RGB2BGR; break;
    case V4L2_PIX_FMT_GREY: type = CV_8UC1; conversion = cv::COLOR_GRAY2BGR; break;
    case V4L2_PIX_FMT_NV12:
    case V4L2_PIX_FMT_NV21:
    case V4L2_PIX_FMT_YUV420:
    case V4L2_PIX_FMT_YVU420:
      rows += h / 2;
      type = CV_8UC1;
      if (format == V4L2_PIX_FMT_NV12) conversion = cv::COLOR_YUV2BGR_NV12;
      if (format == V4L2_PIX_FMT_NV21) conversion = cv::COLOR_YUV2BGR_NV21;
      if (format == V4L2_PIX_FMT_YUV420) conversion = cv::COLOR_YUV2BGR_I420;
      if (format == V4L2_PIX_FMT_YVU420) conversion = cv::COLOR_YUV2BGR_YV12;
      break;
    default:
      throw std::runtime_error("unsupported V4L2 pixel format: " +
        std::string(reinterpret_cast<const char *>(&format), 4));
  }
  const size_t row_bytes = w * CV_ELEM_SIZE(type);
  if (!stride) stride = row_bytes;
  if (stride < row_bytes || (rows - 1) * stride + row_bytes > size) {
    throw std::runtime_error("incomplete V4L2 image");
  }
  cv::Mat raw(rows, w, type, data, stride);
  if (conversion == -1) return raw.clone();
  cv::Mat bgr;
  cv::cvtColor(raw, bgr, conversion);
  return bgr;
}
}  // namespace

std::vector<Device> discover_devices()
{
  std::vector<std::pair<int, std::string>> candidates;
  std::error_code ec;
  for (const auto & entry : fs::directory_iterator("/dev", ec)) {
    const auto name = entry.path().filename().string();
    if (name.rfind("video", 0) != 0 || name.size() <= 5) {
      continue;
    }
    if (name.find_first_not_of("0123456789", 5) == std::string::npos) {
      candidates.emplace_back(std::stoi(name.substr(5)), entry.path().string());
    }
  }
  std::sort(candidates.begin(), candidates.end());

  std::vector<Device> devices;
  for (const auto & [num, path] : candidates) {
    const int fd = ::open(path.c_str(), O_RDWR | O_NONBLOCK | O_CLOEXEC);
    if (fd < 0) {
      continue;
    }
    v4l2_capability cap{};
    if (xioctl(fd, VIDIOC_QUERYCAP, &cap) == 0) {
      const uint32_t caps = (cap.capabilities & V4L2_CAP_DEVICE_CAPS) ?
        cap.device_caps : cap.capabilities;
      if ((caps & V4L2_CAP_VIDEO_CAPTURE) && (caps & V4L2_CAP_STREAMING)) {
        std::vector<uint32_t> formats;
        for (uint32_t idx = 0; ; ++idx) {
          v4l2_fmtdesc fmt{};
          fmt.index = idx;
          fmt.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
          if (xioctl(fd, VIDIOC_ENUM_FMT, &fmt) != 0) {
            break;
          }
          formats.push_back(fmt.pixelformat);
        }
        if (!formats.empty()) {
          devices.push_back({path, read_uvc_serial("video" + std::to_string(num)),
            reinterpret_cast<const char *>(cap.card), reinterpret_cast<const char *>(cap.bus_info),
            std::move(formats)});
        }
      }
    }
    ::close(fd);
  }
  return devices;
}

Capture::Capture(const Config & config)
: path_(config.device), serial_(config.serial), width_(config.width), height_(config.height),
  format_(fourcc(config.input_format))
{
  if (path_.empty()) {
    if (serial_.empty()) throw std::invalid_argument("USB camera requires device or serial");
    for (const auto & d : discover_devices()) {
      if (d.serial == serial_ && (!format_ ||
        std::find(d.formats.begin(), d.formats.end(), format_) != d.formats.end()))
      {
        path_ = d.path;
        break;
      }
    }
    if (path_.empty()) throw std::runtime_error("no matching USB stream for serial " + serial_);
  }
  fd_ = ::open(path_.c_str(), O_RDWR | O_NONBLOCK | O_CLOEXEC);
  if (fd_ < 0) {
    throw std::runtime_error("opening " + path_ + " failed: " + std::strerror(errno));
  }
  try {
    if (serial_.empty()) {
      serial_ = read_uvc_serial(fs::canonical(path_).filename().string());
    }
    v4l2_format fmt{};
    fmt.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    if (!format_ && xioctl(fd_, VIDIOC_G_FMT, &fmt) != 0) {
      throw std::runtime_error("reading V4L2 format on " + path_ + " failed");
    }
    fmt.fmt.pix.width = width_;
    fmt.fmt.pix.height = height_;
    if (format_) fmt.fmt.pix.pixelformat = format_;
    fmt.fmt.pix.field = V4L2_FIELD_NONE;
    if (xioctl(fd_, VIDIOC_S_FMT, &fmt) != 0) {
      throw std::runtime_error("setting V4L2 format on " + path_ + ": " + std::strerror(errno));
    }
    if ((format_ && fmt.fmt.pix.pixelformat != format_) ||
      static_cast<int>(fmt.fmt.pix.width) != width_ ||
      static_cast<int>(fmt.fmt.pix.height) != height_)
    {
      throw std::runtime_error(path_ + " rejected " + config.input_format + " " +
        std::to_string(width_) + "x" + std::to_string(height_));
    }
    format_ = fmt.fmt.pix.pixelformat;
    stride_ = fmt.fmt.pix.bytesperline;

    if (config.fps > 0) {
      v4l2_streamparm parm{};
      parm.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
      parm.parm.capture.timeperframe = {1000, static_cast<uint32_t>(std::lround(config.fps * 1000))};
      if (xioctl(fd_, VIDIOC_S_PARM, &parm) != 0) {
        throw std::runtime_error("setting V4L2 fps on " + path_ + ": " + std::strerror(errno));
      }
    }

    v4l2_requestbuffers req{};
    req.count = 3;
    req.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    req.memory = V4L2_MEMORY_MMAP;
    if (xioctl(fd_, VIDIOC_REQBUFS, &req) != 0 || req.count < 2) {
      throw std::runtime_error("allocating V4L2 mmap buffers on " + path_ + " failed");
    }
    buffers_.resize(req.count);
    for (uint32_t i = 0; i < req.count; ++i) {
      v4l2_buffer buf{};
      buf.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
      buf.memory = V4L2_MEMORY_MMAP;
      buf.index = i;
      if (xioctl(fd_, VIDIOC_QUERYBUF, &buf) != 0) {
        throw std::runtime_error("querying V4L2 buffer failed");
      }
      void * ptr = ::mmap(nullptr, buf.length, PROT_READ | PROT_WRITE, MAP_SHARED, fd_, buf.m.offset);
      if (ptr == MAP_FAILED) {
        throw std::runtime_error("mmap V4L2 buffer failed");
      }
      buffers_[i] = {ptr, buf.length};
    }
    for (uint32_t i = 0; i < req.count; ++i) {
      v4l2_buffer buf{};
      buf.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
      buf.memory = V4L2_MEMORY_MMAP;
      buf.index = i;
      if (xioctl(fd_, VIDIOC_QBUF, &buf) != 0) {
        throw std::runtime_error("queueing V4L2 buffer failed");
      }
    }
    v4l2_buf_type type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    if (xioctl(fd_, VIDIOC_STREAMON, &type) != 0) {
      if (errno == ENOSPC) {
        throw std::runtime_error("starting stream on " + path_ +
          " failed (ENOSPC: USB 2.0 hub bandwidth full; move one camera to a USB 3.0 port or separate USB controller)");
      }
      throw std::runtime_error("starting V4L2 stream on " + path_ + " failed: " + std::strerror(errno));
    }
    streaming_ = true;
  } catch (...) {
    close();
    throw;
  }
}

Capture::~Capture() {close();}

std::optional<Frame> Capture::poll()
{
  if (fd_ < 0) throw std::runtime_error("USB camera is closed");
  pollfd pfd{fd_, POLLIN, 0};
  const int r = ::poll(&pfd, 1, 100);
  if (r == 0 || (r < 0 && errno == EINTR)) {
    return {};
  }
  if (r < 0 || (pfd.revents & (POLLERR | POLLHUP | POLLNVAL))) {
    throw std::runtime_error("V4L2 camera disconnected or failed on " + path_);
  }
  v4l2_buffer latest{};
  bool have_latest = false;
  while (true) {
    v4l2_buffer buf{};
    buf.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    buf.memory = V4L2_MEMORY_MMAP;
    if (xioctl(fd_, VIDIOC_DQBUF, &buf) != 0) {
      if (errno == EAGAIN) {
        break;
      }
      throw std::runtime_error("VIDIOC_DQBUF failed on " + path_);
    }
    if (have_latest && xioctl(fd_, VIDIOC_QBUF, &latest) != 0) {
      throw std::runtime_error("VIDIOC_QBUF failed on " + path_);
    }
    latest = buf;
    have_latest = true;
  }
  if (!have_latest) {
    return {};
  }
  Frame frame;
  if (latest.index >= buffers_.size() || latest.bytesused > buffers_[latest.index].length) {
    throw std::runtime_error("invalid V4L2 buffer on " + path_);
  }
  if (!(latest.flags & V4L2_BUF_FLAG_ERROR) && latest.bytesused) {
    auto * ptr = static_cast<uint8_t *>(buffers_[latest.index].data);
    size_t len = latest.bytesused;
    frame.timestamp_usec = static_cast<uint64_t>(latest.timestamp.tv_sec) * 1000000ULL +
      static_cast<uint64_t>(latest.timestamp.tv_usec);
    if (format_ == V4L2_PIX_FMT_MJPEG || format_ == V4L2_PIX_FMT_JPEG) {
      while (len > 2 && ptr[len - 1] == 0) --len;
      if (len >= 4 && ptr[0] == 0xff && ptr[1] == 0xd8 &&
        ptr[len - 2] == 0xff && ptr[len - 1] == 0xd9)
      {
        frame.jpeg.assign(ptr, ptr + len);
      }
    } else {
      frame.bgr = convert_bgr(format_, width_, height_, stride_, ptr, len);
    }
  }
  if (xioctl(fd_, VIDIOC_QBUF, &latest) != 0) {
    throw std::runtime_error("VIDIOC_QBUF failed on " + path_);
  }
  if (frame.jpeg.empty() && frame.bgr.empty()) return std::nullopt;
  return frame;
}

std::vector<uint8_t> Capture::poll_jpeg(uint64_t & timestamp_usec)
{
  auto frame = poll();
  if (!frame) return {};
  timestamp_usec = frame->timestamp_usec;
  if (frame->jpeg.empty() && !cv::imencode(".jpg", frame->bgr, frame->jpeg)) {
    throw std::runtime_error("JPEG encoding failed on " + path_);
  }
  return std::move(frame->jpeg);
}

void Capture::close() noexcept
{
  if (streaming_ && fd_ >= 0) {
    v4l2_buf_type type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    xioctl(fd_, VIDIOC_STREAMOFF, &type);
    streaming_ = false;
  }
  for (auto & buf : buffers_) {
    if (buf.data && buf.data != MAP_FAILED) {
      ::munmap(buf.data, buf.length);
    }
  }
  buffers_.clear();
  if (fd_ >= 0) {
    ::close(fd_);
    fd_ = -1;
  }
}

}  // namespace usb_camera
