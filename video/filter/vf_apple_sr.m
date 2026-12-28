// Core ML 2x luma super-resolution using an external FP16 model.
#import <CoreML/CoreML.h>
#import <CoreVideo/CoreVideo.h>
#import <Accelerate/Accelerate.h>
#include <arm_neon.h>
#include <stdatomic.h>
#include <math.h>
#include "common/common.h"
#include "common/msg.h"
#include "common/tags.h"
#include "filters/filter_internal.h"
#include "filters/user_filters.h"
#include "options/path.h"
#include "video/mp_image.h"
#include "video/mp_image_pool.h"
#include "video/out/vo.h"
#include "osdep/timer.h"

struct sr_opts {
    char *model;
    bool warmup;
    bool high_depth;
};

struct sr_state {
    struct sr_opts *opts;
    struct mp_image_pool *pool;
    MLModel *model;
    MLDictionaryFeatureProvider *input;
    MLPredictionOptions *options;
    MLMultiArray *luma;
    dispatch_group_t loading;
    bool loaded;
    // One serial producer, at most one unconsumed result. Only the player
    // thread touches filter pins and published timing counters.
    dispatch_queue_t worker;
    dispatch_group_t inference;
    bool busy;
    double preview_pts;
    atomic_bool cancel;
    struct mp_frame pending;
    struct mp_image *result;
    double duration;
    int width, height;
    bool failed;
    int count;
    double elapsed;
};

static MLMultiArray *make_plane(int width, int height)
{
    CVPixelBufferRef buffer = NULL;
    NSDictionary *attrs = @{(id)kCVPixelBufferIOSurfacePropertiesKey: @{}};
    CVReturn rc = CVPixelBufferCreate(NULL, width, height, kCVPixelFormatType_OneComponent16Half,
                                      (CFDictionaryRef)attrs, &buffer);
    if (rc != kCVReturnSuccess)
        return nil;
    MLMultiArray *array = [[MLMultiArray alloc] initWithPixelBuffer:buffer
                                        shape:@[@1, @1, @(height), @(width)]];
    CVPixelBufferRelease(buffer);
    return [array autorelease];
}

static bool load_graph(struct mp_filter *f, const char *path)
{
    struct sr_state *s = f->priv;
    NSString *name = [NSString stringWithUTF8String:path];
    if (!name) {
        MP_ERR(f, "The model path is not valid UTF-8.\n");
        return false;
    }
    NSURL *url = [NSURL fileURLWithPath:name];
    MLModelConfiguration *config = [[[MLModelConfiguration alloc] init] autorelease];
    config.computeUnits = MLComputeUnitsCPUAndNeuralEngine;
    NSError *err = nil;
    s->model = [[MLModel modelWithContentsOfURL:url configuration:config error:&err] retain];
    if (!s->model) {
        if (err)
            MP_ERR(f, "%s\n", err.localizedDescription.UTF8String);
        return false;
    }
    MLModelDescription *desc = s->model.modelDescription;
    MLMultiArrayConstraint *source = desc.inputDescriptionsByName[@"luma"].multiArrayConstraint;
    NSArray *shape = source.shape;
    if (shape.count != 4 || [shape[0] intValue] != 1 || [shape[1] intValue] != 1 ||
        source.dataType != MLMultiArrayDataTypeFloat16)
    {
        MP_ERR(f, "The model input must be an FP16 array 'luma' of shape (1, 1, H, W).\n");
        return false;
    }
    s->width = [shape[3] intValue];
    s->height = [shape[2] intValue];
    if (s->width <= 14 || s->height <= 14 || s->width > 4096 || s->height > 2160) {
        MP_ERR(f, "Unsupported Core ML tile size %dx%d.\n", s->width, s->height);
        return false;
    }
    MLMultiArrayConstraint *output =
        desc.outputDescriptionsByName[@"upscaled"].multiArrayConstraint;
    if (output.dataType != MLMultiArrayDataTypeFloat16 ||
        ![output.shape isEqualToArray:@[@1, @1, @(2*s->height), @(2*s->width)]])
    {
        MP_ERR(f, "Expected FP16 output 'upscaled' of shape (1, 1, 2H, 2W).\n");
        return false;
    }
    s->luma = [make_plane(s->width, s->height) retain];
    MLMultiArray *out = make_plane(s->width * 2, s->height * 2);
    if (!s->luma || !out)
        return false;
    s->input = [[MLDictionaryFeatureProvider alloc] initWithDictionary:@{@"luma":s->luma}
                                                               error:&err];
    s->options = [[MLPredictionOptions alloc] init];
    s->options.outputBackings = @{@"upscaled":out};
    if (!s->input)
        return false;
    if (s->opts->warmup) {
        [s->luma getMutableBytesWithHandler:^(void *bytes, NSInteger length, NSArray *strides) {
            memset(bytes, 0, length);
        }];
        if (![s->model predictionFromFeatures:s->input options:s->options error:&err]) {
            if (err)
                MP_ERR(f, "%s\n", err.localizedDescription.UTF8String);
            return false;
        }
    }
    return true;
}

static bool finish_loading(struct sr_state *s, dispatch_time_t timeout)
{
    if (!s->loading)
        return true;
    if (dispatch_group_wait(s->loading, timeout) != 0)
        return false;
    dispatch_release(s->loading);
    s->loading = NULL;
    s->failed = !s->loaded;
    return true;
}

static void reset(struct mp_filter *f)
{
    struct sr_state *s = f->priv;
    s->preview_pts = MP_NOPTS_VALUE;
    if (s->worker) {
        atomic_store(&s->cancel, true);
        dispatch_sync(s->worker, ^{});
        atomic_store(&s->cancel, false);
    }
    if (!s->loading && s->loaded)
        s->failed = false;
    if (s->busy) {
        mp_frame_unref(&s->pending);
        mp_image_unrefp(&s->result);
        s->busy = false;
    }
}

static void destroy(struct mp_filter *f)
{
    struct sr_state *s = f->priv;
    @autoreleasepool {
        reset(f);
        if (s->worker)
            dispatch_release(s->worker);
        if (s->inference)
            dispatch_release(s->inference);
        finish_loading(s, DISPATCH_TIME_FOREVER);
        [s->input release];
        [s->luma release];
        [s->options release];
        [s->model release];
    }
}

// Match libplacebo's UNORM texture input. Limited-range 10-bit video is
// left-aligned in 16 bits. Full-range samples span the whole 10-bit range.
static float sample_scale(struct mp_image *src, struct mp_image *dst, int bits)
{
    if (mp_imgfmt_is_apple_sr(dst->imgfmt) && bits == 10 &&
        src->params.repr.levels != PL_COLOR_LEVELS_FULL)
        return 64.0f / 65535;
    return 1.0f / ((1 << bits) - 1);
}

static void pack_luma(struct mp_image *src, int left, int top, int w, int h,
                      MLMultiArray *array, int bits, int shift, float mul)
{
    float32x4_t scale = vdupq_n_f32(mul);
    [array getMutableBytesWithHandler:^(void *bytes, NSInteger length,
                                        NSArray<NSNumber *> *strides) {
        int stride = [strides[2] intValue];
        for (int y = 0; y < h; y++) {
            const uint8_t *row = src->planes[0] + (top + y) * src->stride[0];
            __fp16 *dst = (__fp16 *)bytes + y * stride;
            int x = 0;
            for (; x + 8 <= w; x += 8) {
                uint16x8_t v = bits == 8 ? vmovl_u8(vld1_u8(row + left + x))
                                         : vld1q_u16((const uint16_t *)row + left + x);
                if (shift)
                    v = vshrq_n_u16(v, 6);
                float32x4_t lo = vcvtq_f32_u32(vmovl_u16(vget_low_u16(v)));
                float32x4_t hi = vcvtq_f32_u32(vmovl_high_u16(v));
                vst1q_f16(dst + x, vcombine_f16(vcvt_f16_f32(vmulq_f32(lo, scale)),
                                                vcvt_f16_f32(vmulq_f32(hi, scale))));
            }
            for (; x < w; x++) {
                unsigned v = bits == 8 ? row[left+x] : ((const uint16_t *)row)[left+x] >> shift;
                dst[x] = v * mul;
            }
        }
    }];
}

static void unpack_luma(struct mp_image *dst, MLMultiArray *out, int dx, int dy,
                        int sx, int sy, int w, int h, int bits, int shift)
{
    const int stride = [out.strides[2] intValue];
    float max_value = (1 << bits) - 1;
    float16x8_t scale = vdupq_n_f16(max_value);
    [out getBytesWithHandler:^(const void *bytes, NSInteger length) {
        for (int y = 0; y < h; y++) {
            const __fp16 *row = (const __fp16 *)bytes + (sy + y) * stride + sx;
            uint8_t *target = dst->planes[0] + (dy + y) * dst->stride[0];
            if (mp_imgfmt_is_apple_sr(dst->imgfmt)) {
                memcpy((__fp16 *)target + dx, row, w * sizeof(*row));
                continue;
            }
            int x = 0;
            for (; x + 8 <= w; x += 8) {
                float16x8_t v = vminq_f16(vld1q_f16(row+x), vdupq_n_f16(1));
                uint16x8_t q = vcvtnq_u16_f16(vmulq_f16(v, scale));
                if (bits == 8)
                    vst1_u8(target+dx+x, vqmovn_u16(q));
                else
                    vst1q_u16((uint16_t *)target+dx+x, shift ? vshlq_n_u16(q, 6) : q);
            }
            for (; x < w; x++) {
                int v = lrintf((__fp16)(MPCLAMP((float)row[x], 0, 1) * max_value));
                if (bits == 8)
                    target[dx+x] = v;
                else
                    ((uint16_t *)target)[dx+x] = v << shift;
            }
        }
    }];
}

// Valid regions abut. The last tile touches the physical edge, so every
// convolution sees the same clamped samples there as in the uncut image.
struct span { int start, end; };
static struct span span_for(int start, int length, int tile)
{
    const int halo = 7;
    int origin = MPMIN(MPMAX(start - halo, 0), length - tile);
    int end = origin + tile;
    return (struct span){origin, end == length ? end : end - halo};
}

static bool infer(struct mp_filter *f, struct mp_image *src, struct mp_image *dst,
                  int bits, int shift)
{
    struct sr_state *s = f->priv;
    int w = s->width, h = s->height;
    float mul = sample_scale(src, dst, bits);
    for (int y = 0; y < src->h;) {
        struct span rows = span_for(y, src->h, h);
        for (int x = 0; x < src->w;) {
            if (atomic_load(&s->cancel))
                return false;
            struct span cols = span_for(x, src->w, w);
            @autoreleasepool {
                pack_luma(src, cols.start, rows.start, w, h, s->luma, bits, shift, mul);
                NSError *err = nil;
                id<MLFeatureProvider> prediction = [s->model predictionFromFeatures:s->input
                                                         options:s->options error:&err];
                MLMultiArray *out = [prediction featureValueForName:@"upscaled"].multiArrayValue;
                if (!out || out.dataType != MLMultiArrayDataTypeFloat16 ||
                    ![out.shape isEqualToArray:@[@1, @1, @(2*h), @(2*w)]] ||
                    [out.strides[3] intValue] != 1) {
                    MP_ERR(f, "Core ML prediction failed: %s\n",
                           err ? err.localizedDescription.UTF8String : "unexpected output");
                    return false;
                }
                unpack_luma(dst, out, 2*x, 2*y, 2*(x-cols.start), 2*(y-rows.start),
                            2*(cols.end-x), 2*(rows.end-y), bits, shift);
            }
            x = cols.end;
        }
        y = rows.end;
    }
    return true;
}

static bool scale_chroma(struct mp_image *src, struct mp_image *dst, int bits, int shift)
{
    if (mp_imgfmt_is_apple_sr(dst->imgfmt)) {
        int width = mp_image_plane_w(src, 1);
        int height = mp_image_plane_h(src, 1);
        bool packed = src->num_planes == 2;
        float mul = sample_scale(src, dst, bits);
        for (int n = 1; n <= 2; n++) {
            for (int y = 0; y < height; y++) {
                int plane = packed ? 1 : n;
                const uint8_t *row = src->planes[plane] + y * src->stride[plane];
                uint16_t *line = (uint16_t *)(dst->planes[n] + y * dst->stride[n]);
                for (int x = 0; x < width; x++) {
                    int i = packed ? 2*x + n - 1 : x;
                    int v = bits == 8 ? row[i] : ((const uint16_t *)row)[i] >> shift;
                    // Match UNORM sampling of the source without a half-float conversion.
                    line[x] = lrintf(MPMIN(v, (1 << bits) - 1) * mul * 65535.0f);
                }
            }
        }
        return true;
    }
    for (int n = 1; n < src->num_planes; n++) {
        vImage_Buffer in = {src->planes[n], mp_image_plane_h(src, n),
                            mp_image_plane_w(src, n), src->stride[n]};
        vImage_Buffer out = {dst->planes[n], 2 * in.height, 2 * in.width,
                             dst->stride[n]};
        bool planar = src->num_planes == 3;
        vImage_Error error;
        if (bits == 8) {
            error = planar ? vImageScale_Planar8(&in, &out, NULL, 0)
                           : vImageScale_CbCr8(&in, &out, NULL, 0);
        } else {
            error = planar ? vImageScale_Planar16U(&in, &out, NULL, 0)
                           : vImageScale_CbCr16U(&in, &out, NULL, 0);
            if (error)
                return false;
            for (int y = 0; y < out.height; y++) {
                uint16_t *row = (uint16_t *)(dst->planes[n] + y * dst->stride[n]);
                for (int x = 0; x < out.width * (planar ? 1 : 2); x++)
                    row[x] = shift ? MPMIN(row[x] + 32, 0xffc0) & 0xffc0 : MPMIN(row[x], 1023);
            }
        }
        if (error)
            return false;
    }
    return true;
}

static bool supports_frame(struct sr_state *s, struct mp_image *src)
{
    if (src->w < s->width || src->h < s->height || src->w > 4096 || src->h > 2160)
        return false;
    // Reject pathological graphs whose 7-pixel halos leave almost no output.
    int nx = 1 + (src->w - 15) / (s->width - 14);
    int ny = 1 + (src->h - 15) / (s->height - 14);
    if (nx * ny > 512)
        return false;
    return src->imgfmt == IMGFMT_NV12 || src->imgfmt == IMGFMT_420P ||
           src->imgfmt == IMGFMT_P010 || src->imgfmt == mp_imgfmt_from_name(bstr0("yuv420p10")) ||
           src->imgfmt == mp_imgfmt_from_name(bstr0("yuv444p10"));
}

static struct mp_image *upscale(struct mp_filter *f, struct mp_image *src, bool direct)
{
    struct sr_state *s = f->priv;
    int bits = src->fmt.bpp[0] == 8 ? 8 : 10;
    int shift = src->imgfmt == IMGFMT_P010 ? 6 : 0;
    // Allocate complete chroma samples before cropping odd edges.
    int fmt = src->imgfmt;
    if (direct)
        fmt = src->fmt.chroma_xs ? IMGFMT_410PH : IMGFMT_420PH;
    struct mp_image *dst = mp_image_pool_get(s->pool, fmt,
                                             2*MP_ALIGN_UP(src->w, 2),
                                             2*MP_ALIGN_UP(src->h, 2));
    if (!dst)
        return NULL;
    mp_image_set_size(dst, 2*src->w, 2*src->h);
    mp_image_copy_attributes(dst, src);
    if (direct) {
        // A preceding format conversion can leave the input's old bit encoding.
        // Store the depth libplacebo uses after normalizing the source samples.
        int depth = bits == 10 && src->params.repr.levels != PL_COLOR_LEVELS_FULL ? 16 : bits;
        dst->params.repr.bits = (struct pl_bit_encoding){
            .sample_depth = depth, .color_depth = depth,
        };
        if (fmt == IMGFMT_420PH)
            dst->params.chroma_location = PL_CHROMA_CENTER;
    }
    struct mp_rect crop = src->params.crop;
    dst->params.crop = (struct mp_rect){2*crop.x0, 2*crop.y0, 2*crop.x1, 2*crop.y1};
    if (!infer(f, src, dst, bits, shift) || !scale_chroma(src, dst, bits, shift)) {
        talloc_free(dst);
        return NULL;
    }
    return dst;
}

static void run_inference(struct mp_filter *f, bool direct)
{
    struct sr_state *s = f->priv;
    dispatch_group_enter(s->inference);
    dispatch_async(s->worker, ^{
        @autoreleasepool {
            double start = mp_time_sec();
            s->result = upscale(f, s->pending.data, direct);
            s->duration = mp_time_sec() - start;
        }
        // Publish the result before waking mpv. reset() fences the wakeup too.
        dispatch_group_leave(s->inference);
        mp_filter_wakeup(f);
    });
}

static void process(struct mp_filter *f)
{
    struct sr_state *s = f->priv;
    bool requested = mp_pin_in_needs_data(f->ppins[1]);
    struct mp_stream_info *stream = mp_filter_find_stream_info(f);
    bool direct = s->opts->high_depth && stream && stream->last_user_filter == f &&
                  stream->dr_vo && !strcmp(stream->dr_vo->driver->name, "gpu-next");
    if (s->busy) {
        if (!requested || dispatch_group_wait(s->inference, DISPATCH_TIME_NOW) != 0)
            return;
        // The user can append a filter while a half-float frame is in flight.
        // Retry that one input in its native format before feeding the new filter.
        if (s->result && !direct && mp_imgfmt_is_apple_sr(s->result->imgfmt)) {
            mp_image_unrefp(&s->result);
            run_inference(f, false);
            return;
        }
        if (s->result) {
            talloc_free(s->pending.data);
            s->pending.data = s->result;
            s->result = NULL;
            s->elapsed += s->duration;
            s->count++;
        } else {
            s->failed = true;
            MP_ERR(f, "Apple SR unavailable, passing original frames through.\n");
        }
        mp_pin_in_write(f->ppins[1], s->pending);
        s->pending = (struct mp_frame){0};
        s->busy = false;
        requested = false;
    }
    // Stay one frame ahead once running. A downstream fps filter can now
    // display its duplicate while the next source frame is processed.
    if (!requested && (s->failed || !s->count))
        return;
    if (!mp_pin_out_request_data(f->ppins[0]))
        return;
    struct mp_frame frame = mp_pin_out_read(f->ppins[0]);
    // On a paused preset change mpv seeks back to the displayed frame.
    // Pass decoder preroll through without running the CNN on discarded frames.
    bool preroll = false;
    if (frame.type == MP_FRAME_VIDEO && s->preview_pts != MP_NOPTS_VALUE) {
        double pts = mp_frame_get_pts(frame);
        preroll = pts != MP_NOPTS_VALUE && pts < s->preview_pts - 0.005;
        if (!preroll)
            s->preview_pts = MP_NOPTS_VALUE;
    }
    if (frame.type != MP_FRAME_VIDEO || preroll || !finish_loading(s, DISPATCH_TIME_NOW) ||
        s->failed || !supports_frame(s, frame.data)) {
        if (requested)
            mp_pin_in_write(f->ppins[1], frame);
        else
            mp_pin_out_unread(f->ppins[0], frame);
        return;
    }
    s->busy = true;
    s->pending = frame;
    run_inference(f, direct);
    mp_pin_out_request_data(f->ppins[0]);
}

static bool command(struct mp_filter *f, struct mp_filter_command *cmd)
{
    struct sr_state *s = f->priv;
    if (cmd->type == MP_FILTER_COMMAND_TEXT && cmd->arg && !strcmp(cmd->cmd, "preview")) {
        char *end = NULL;
        double pts = strtod(cmd->arg, &end);
        if (end == cmd->arg || *end || !isfinite(pts))
            return false;
        s->preview_pts = pts;
        return true;
    }
    if (cmd->type != MP_FILTER_COMMAND_GET_META)
        return false;
    finish_loading(s, DISPATCH_TIME_NOW);
    struct mp_tags *tags = talloc_zero(NULL, struct mp_tags);
    mp_tags_set_str(tags, "model", s->opts->model);
    mp_tags_set_str(tags, "failed", s->failed ? "yes" : "no");
    mp_tags_set_str(tags, "frames", mp_tprintf(32, "%d", s->count));
    if (s->count)
        mp_tags_set_str(tags, "ms", mp_tprintf(32, "%.3f", 1000*s->elapsed/s->count));
    *(struct mp_tags **)cmd->res = tags;
    return true;
}

static const struct mp_filter_info info = {
    .name = "apple-sr", .process = process, .reset = reset, .destroy = destroy,
    .command = command, .priv_size = sizeof(struct sr_state),
};

static struct mp_filter *create(struct mp_filter *parent, void *options)
{
    struct mp_filter *f = mp_filter_create(parent, &info);
    if (!f) {
        talloc_free(options);
        return NULL;
    }
    struct sr_state *s = f->priv;
    atomic_init(&s->cancel, false);
    s->opts = talloc_steal(s, options);
    s->preview_pts = MP_NOPTS_VALUE;
    s->pool = mp_image_pool_new(s);
    dispatch_queue_attr_t attr = dispatch_queue_attr_make_with_qos_class(
        DISPATCH_QUEUE_SERIAL, QOS_CLASS_USER_INITIATED, 0);
    s->worker = dispatch_queue_create("io.mpv.apple-sr", attr);
    s->inference = dispatch_group_create();
    if (!s->opts->model || !s->opts->model[0]) {
        MP_FATAL(f, "'model' parameter must be set.\n");
        talloc_free(f);
        return NULL;
    }
    char *path = mp_get_user_path(s, f->global, s->opts->model);
    MP_VERBOSE(f, "Core ML CPU+ANE: %s\n", path);
    if (s->opts->warmup) {
        // Playback may continue on the original frames while Core ML specializes.
        // The group fences all model fields before use and before filter teardown.
        s->loading = dispatch_group_create();
        dispatch_group_async(s->loading, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
            @autoreleasepool {
                s->loaded = load_graph(f, path);
                if (!s->loaded)
                    MP_ERR(f, "Core ML model load or warmup failed: %s\n", path);
            }
        });
    } else {
        @autoreleasepool {
            s->loaded = load_graph(f, path);
        }
        if (!s->loaded) {
            MP_ERR(f, "Core ML load failed: %s\n", path);
            talloc_free(f);
            return NULL;
        }
    }
    mp_filter_add_pin(f, MP_PIN_IN, "in");
    mp_filter_add_pin(f, MP_PIN_OUT, "out");
    return f;
}

#define OPT_BASE_STRUCT struct sr_opts
static const struct m_option options[] = {
    {"model", OPT_STRING(model)},
    {"warmup", OPT_BOOL(warmup)},
    {"high-depth", OPT_BOOL(high_depth)},
    {0}
};

const struct mp_user_filter_entry vf_apple_sr = {
    .desc = {
        .description = "Apple Core ML luma super-resolution",
        .name = "apple-sr",
        .priv_size = sizeof(struct sr_opts),
        .options = options,
    },
    .create = create,
};
