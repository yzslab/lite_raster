// ============================================================================
// 7. Publish (pair_count, overflow) into MappedPairSlots
// ============================================================================

__global__ void latch_capacity_overflow(SessionBuffers buf, const StepControl* ctrl) {
    int* retry = buf.capacity_retry;
    const uint32_t flags = *buf.d_overflow;
    if (!retry[0] && flags) {
        retry[0] = ctrl->step;
        retry[1] = *buf.d_pair_count;
        retry[2] = *buf.d_large_count;
        retry[3] = int(flags);
    }
    // Avoid handing a partial intersection list to sorting, even on later
    // steps that were already queued. The optimizer and probes check the latch.
    if (retry[0]) *buf.d_pair_count = 0;
}

__global__ void fast_publish_mapped_kernel(SessionBuffers buf, const StepControl* __restrict__ ctrl,
                                           int reset_scratch_words) {
    if (threadIdx.x == 0) {
        const int slot = ctrl->mapped_slot;
        buf.mapped_counts[slot] = *buf.d_pair_count;
        buf.mapped_flags[slot] = *buf.d_overflow;
        if (buf.entropy_reciprocals && ctrl->entropy_weight > 0.f) {
            #pragma unroll
            for (int camera = 0; camera < kMaxViews; ++camera) {
                const int count = buf.d_vis_counts[camera];
                buf.entropy_reciprocals[camera] = count > 0 ? __fdividef(1.f, float(count)) : 0.f;
            }
        }
        if (buf.workload && ctrl->step >= 0 && ctrl->step < buf.workload_slots) {
            int* record = buf.workload + ctrl->step * kWorkloadWords;
            record[0] = ctrl->step;
            record[1] = ctrl->n;
            record[2] = *buf.d_pair_count;
            record[3] = *buf.d_overflow;
            #pragma unroll
            for (int camera = 0; camera < kMaxViews; ++camera)
                record[4 + camera] = buf.d_vis_counts[camera];
        }
        if (reset_scratch_words >= 0) {
            *buf.d_pair_count = 0;
            *buf.d_large_count = 0;
            *buf.d_overflow = 0u;
            #pragma unroll
            for (int camera = 0; camera < kMaxViews; ++camera) buf.d_vis_counts[camera] = 0;
        }
    }
    // Tile planning is complete and the next projection also waits for this branch.
    for (int word = threadIdx.x; word < reset_scratch_words; word += blockDim.x)
        buf.parallel_plan_scratch[word] = 0;
}
