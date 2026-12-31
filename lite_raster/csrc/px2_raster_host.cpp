#include "px2_raster_host.h"

namespace {

std::tuple<Tensor, Tensor, Tensor, std::vector<Tensor>> render_autograd(
    const Tensor& xy, const Tensor& conics, const Tensor& opacity, const std::optional<Tensor>& colors,
    const std::optional<Tensor>& bg, const Tensor& offsets, const Tensor& ids, int width, int height,
    int source_tile_height, bool return_hit, bool rgb_only, const std::optional<Tensor>& splats) {
    return render(xy, conics, opacity, colors, bg, offsets, ids, width, height, source_tile_height,
                  return_hit, rgb_only, splats);
}

std::vector<Tensor> adjoint_autograd(
    const Tensor& xy, const Tensor& conics, const Tensor& opacity, const std::optional<Tensor>& colors,
    const std::optional<Tensor>& bg, const Tensor& ids, const std::vector<Tensor>& saved,
    const std::optional<Tensor>& rgb, const std::optional<Tensor>& alpha, bool absgrad, bool moments,
    bool background_gradient, double frequency_threshold, const std::optional<Tensor>& rgb_packed,
    const std::optional<Tensor>& rgb_inverse, const std::optional<Tensor>& private_gradients) {
    return adjoint(xy, conics, opacity, colors, bg, ids, saved, rgb, alpha, absgrad, moments,
                   background_gradient, frequency_threshold, rgb_packed, rgb_inverse, private_gradients);
}

}  // namespace

PYBIND11_MODULE(_lite_raster_px2_raster_host, m) {
    m.def("render", &render_autograd, pybind11::arg("xy"), pybind11::arg("conics"), pybind11::arg("opacity"),
          pybind11::arg("colors"), pybind11::arg("bg"), pybind11::arg("offsets"), pybind11::arg("ids"),
          pybind11::arg("width"), pybind11::arg("height"), pybind11::arg("source_tile_height"),
          pybind11::arg("return_hit"), pybind11::arg("rgb_only") = false, pybind11::arg("splats") = pybind11::none(),
          pybind11::call_guard<pybind11::gil_scoped_release>());
    m.def("adjoint", &adjoint_autograd, pybind11::arg("xy"), pybind11::arg("conics"),
          pybind11::arg("opacity"), pybind11::arg("colors"), pybind11::arg("bg"),
          pybind11::arg("ids"), pybind11::arg("saved"), pybind11::arg("rgb"),
          pybind11::arg("alpha"), pybind11::arg("absgrad"), pybind11::arg("moments"),
          pybind11::arg("background_gradient"), pybind11::arg("frequency_threshold") = -1.,
          pybind11::arg("rgb_packed") = pybind11::none(), pybind11::arg("rgb_inverse") = pybind11::none(),
          pybind11::arg("private_gradients") = pybind11::none(),
          pybind11::call_guard<pybind11::gil_scoped_release>());
}
