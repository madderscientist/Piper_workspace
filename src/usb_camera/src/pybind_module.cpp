#include "usb_camera/capture.hpp"

#include <memory>

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

namespace py = pybind11;
using usb_camera::Capture;

PYBIND11_MODULE(_core, module)
{
  module.def("discover_devices", [] {
    std::vector<usb_camera::Device> discovered;
    {
      py::gil_scoped_release release;
      discovered = usb_camera::discover_devices();
    }
    py::list devices;
    for (const auto & device : discovered) {
      py::dict info;
      info["device"] = device.path;
      info["serial"] = device.serial;
      info["card"] = device.card;
      info["bus_info"] = device.bus_info;
      devices.append(info);
    }
    return devices;
  });

  py::class_<Capture>(module, "Capture")
  .def(py::init([](const std::string & device, const std::string & serial, int width, int height,
      double fps, const std::string & format) {
      py::gil_scoped_release release;
      return std::make_unique<Capture>(usb_camera::Config{device, serial, width, height, fps, format});
    }))
  .def("read", [](Capture & camera) -> py::object {
      std::optional<usb_camera::Frame> frame;
      {
        py::gil_scoped_release release;
        frame = camera.poll();
      }
      if (!frame) return py::none();
      if (!frame->jpeg.empty()) {
        return py::make_tuple(frame->timestamp_usec,
          py::bytes(reinterpret_cast<const char *>(frame->jpeg.data()), frame->jpeg.size()));
      }
      // The array owns the converted pixels, never the requeued mmap buffer.
      auto * image = new cv::Mat(std::move(frame->bgr));
      py::capsule owner(image, [](void * ptr) {delete static_cast<cv::Mat *>(ptr);});
      return py::make_tuple(frame->timestamp_usec,
        py::array_t<uint8_t>({image->rows, image->cols, 3}, image->data, owner));
    })
  .def("close", &Capture::close, py::call_guard<py::gil_scoped_release>());
}
