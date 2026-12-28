#pragma once

#include <cub/cub.cuh>

namespace lite_raster::radix {

#if CUB_VERSION < 200800
namespace agents = cub;
#else
namespace agents = cub::detail::radix_sort;
#endif

template<int Threads, int Items>
struct FixedScaling {
    enum { BLOCK_THREADS = Threads, ITEMS_PER_THREAD = Items };
};

template<class Key, class Value, int Threads, int Items>
using StableOnesweep = agents::AgentRadixSortOnesweep<
    cub::AgentRadixSortOnesweepPolicy<Threads, Items, Key, 1, cub::RADIX_RANK_MATCH_EARLY_COUNTS_ANY,
        cub::BLOCK_SCAN_RAKING_MEMOIZE, cub::RADIX_SORT_STORE_DIRECT, 8, FixedScaling<Threads, Items>>,
    false, Key, Value, int, int>;

template<class Key, int Threads, int Items>
using Histogram = agents::AgentRadixSortHistogram<
    cub::AgentRadixSortHistogramPolicy<Threads, Items, 1, Key, 8>, false, Key, int>;

}  // namespace lite_raster::radix
