#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include <opencv2/core/mat.hpp>

namespace usb_camera
{
struct Device
{
  std::string path;
  std::string serial;
  std::string card;
  std::string bus_info;
  std::vector<uint32_t> formats;
};

std::vector<Device> discover_devices();

struct Config
{
  std::string device;
  std::string serial;
  int width = 0;
  int height = 0;
  double fps = 0;
  std::string input_format;
};

struct Frame
{
  uint64_t timestamp_usec = 0;
  std::vector<uint8_t> jpeg;
  cv::Mat bgr;
};

class Capture
{
public:
  explicit Capture(const Config & config);
  ~Capture();
  Capture(const Capture &) = delete;
  Capture & operator=(const Capture &) = delete;

  const std::string & path() const {return path_;}
  const std::string & serial() const {return serial_;}
  int width() const {return width_;}
  int height() const {return height_;}
  std::optional<Frame> poll();
  std::vector<uint8_t> poll_jpeg(uint64_t & timestamp_usec);
  void close() noexcept;

private:
  struct Buffer
  {
    void * data = nullptr;
    size_t length = 0;
  };
  std::string path_, serial_;
  int fd_ = -1;
  int width_, height_;
  uint32_t format_ = 0;
  size_t stride_ = 0;
  bool streaming_ = false;
  std::vector<Buffer> buffers_;
};
}  // namespace usb_camera
