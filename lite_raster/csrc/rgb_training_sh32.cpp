// Enable the packed Adam binding without compiling the Bucket raster host.
#include <torch/csrc/utils/pybind.h>
#include <pybind11/stl.h>
#include "rgb_adam_host.h"

PYBIND11_MODULE(_lite_raster_rgb_training_sh32, m) {
    m.def("adam", &lite_raster::rgb_adam::packed_adam);
}
